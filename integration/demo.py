"""M6 end-to-end scenario on the Warehouse domain: every milestone working on one dataset.

Run: python -m integration.demo            (MiniLM embeddings, 2,000 products, 3-node cluster)
     python -m integration.demo --quick    (hash embeddings, 200 products)
Exits non-zero if any step produces a wrong result.
"""

import argparse
import json
import random
import sys
import threading
import time
from contextlib import ExitStack, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

from integration import domain
from integration.integrated_db import IntegratedDB
from transactions.errors import TransactionError

QUERY = "waterproof gear for rainy hiking"
FILTERS = [("category", "==", "outdoor")]


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(f"demo check failed: {message}")


def _total_stock(idb) -> int:
    return idb.query("stock").aggregate(("sum", "qty", "total"))[0][0]


def _transfer(idb, rng, stock_ids) -> bool:
    """Move a few units between two stock rows in one SERIALIZABLE transaction."""
    source, target = rng.sample(stock_ids, 2)
    amount = rng.randint(1, 5)
    with idb.transaction() as tx:
        have = tx.get("stock", source)
        if have[2] < amount:
            return False
        tx.update("stock", source, {"qty": have[2] - amount})
        tx.update("stock", target, {"qty": tx.get("stock", target)[2] + amount})
    return True


def _transactions(idb, threads: int = 4, per_thread: int = 25) -> dict:
    stock_ids = [row[0] for row in idb.query("stock").select("row_id").all()]
    counts = {"committed": 0, "retried": 0, "skipped": 0}
    lock = threading.Lock()

    def worker(seed):
        rng = random.Random(seed)
        for _ in range(per_thread):
            while True:
                try:
                    outcome = "committed" if _transfer(idb, rng, stock_ids) else "skipped"
                    break
                except TransactionError:
                    outcome = None
                    with lock:
                        counts["retried"] += 1
            with lock:
                counts[outcome] += 1

    started = time.perf_counter()
    pool = [threading.Thread(target=worker, args=(seed,)) for seed in range(threads)]
    for thread in pool:
        thread.start()
    for thread in pool:
        thread.join()
    counts["seconds"] = round(time.perf_counter() - started, 3)
    counts["threads"] = threads
    return counts


def run(path: Path, n_products: int = 2000, embedder=None, with_cluster: bool = True) -> dict:
    path = Path(path)
    report = {}
    data = domain.generate(n_products)
    with ExitStack() as stack:
        cluster = None
        if with_cluster:
            from distributed import Cluster
            cluster = stack.enter_context(Cluster(path / "cluster", nodes=3, shards=3, replicas=2, dimension=2))
        idb = IntegratedDB(path / "db", cluster=cluster, embedder=embedder)
        stack.callback(idb.close)  # no-op once the crash below has closed it
        table, column = domain.EMBED_COLUMN
        domain.load(idb, data, table_options={table: {"embed_column": column}})
        report["loaded"] = {name: len(rows) for name, rows in data.items()}

        # M4: concurrent transfers keep total stock constant.
        total = _total_stock(idb)
        report["transactions"] = _transactions(idb)
        _check(_total_stock(idb) == total, "concurrent transfers changed total stock")

        # M2 + M3: indexed lookup, join, aggregate, plans.
        outdoor = idb.query("product").filter("category", "==", "outdoor").all()
        plan_lookup = idb.explain()
        _check(plan_lookup.startswith("IndexLookup(product.category)"), "category index not used")
        with idb.snapshot("stock", "product") as engine:
            joined = engine.join("stock", "product", "product_id", "id")
            plan_join = engine.explain()
        _check(len(joined) == len(data["stock"]), "stock-product join lost rows")
        by_status = idb.query("shipment").group_by("status").order_by("-n").aggregate(("count", "*", "n"))
        report["queries"] = {"outdoor_products": len(outdoor), "joined_rows": len(joined),
                             "shipments_by_status": by_status}
        report["plan"] = {"index_lookup": plan_lookup, "join": plan_join}
        semantic_before = idb.semantic("product", QUERY, 5, FILTERS)

        # M4 recovery: a committed transfer survives, an in-flight one is undone.
        _transfer(idb, random.Random(99), [row[0] for row in idb.query("stock").select("row_id").all()])
        total = _total_stock(idb)
        loser = idb.db.begin()
        victim = idb.query("stock").limit(1).all()[0]
        loser.update("stock", victim[0], {"qty": victim[3] + 1000})
        idb.db.simulate_crash()
        started = time.perf_counter()
        idb = IntegratedDB(path / "db", cluster=cluster, embedder=embedder)
        recovery_ms = (time.perf_counter() - started) * 1000
        stack.callback(idb.close)
        after = idb.query("stock").filter("row_id", "==", victim[0]).all()[0]
        report["recovery"] = {
            "reopen_ms": round(recovery_ms, 1), "conserved": _total_stock(idb) == total,
            "loser_undone": after[3] == victim[3], "vector_index": idb.vector_source[table],
            "semantic_unchanged": idb.semantic("product", QUERY, 5, FILTERS) == semantic_before,
        }
        # semantic_unchanged is reported, not checked: a rebuilt IVF index retrains its clusters.
        _check(report["recovery"]["conserved"] and report["recovery"]["loser_undone"],
               f"recovery: {report['recovery']}")

        # M5: per-warehouse totals replicated in the cluster survive a leader failure.
        report["failover"] = {"ran": cluster is not None}
        if cluster is not None:
            from distributed import Write
            totals = idb.query("stock").group_by("warehouse_id").aggregate(("sum", "qty", "t"))
            cluster.transact([Write(f"warehouse-{wid}", str(t)) for wid, t in totals], request_id="totals")
            old_leader = cluster.leader
            started = time.perf_counter()
            cluster.stop_node(old_leader)
            rows = idb.query("cluster").all()
            report["failover"].update({
                "old_leader": old_leader, "new_leader": cluster.leader, "rows_after_failure": len(rows),
                "read_after_failure_ms": round((time.perf_counter() - started) * 1000, 1)})
            cluster.start_node(old_leader)
            _check(len(rows) == len(totals) and cluster.leader != old_leader, "cluster failover")

        # Bonus: hybrid search (structured filter + semantic ranking).
        def hits(filters=()):
            return [{"name": row[2], "category": row[3], "score": round(score, 4)}
                    for row, score in idb.semantic("product", QUERY, 5, filters)]

        report["semantic"] = {"query": QUERY, "model": idb.embedder.manifest["model_id"],
                              "filtered": hits(FILTERS), "unfiltered": hits()}
        _check(bool(report["semantic"]["filtered"]), "hybrid search returned nothing")
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="hash embeddings and 200 products")
    parser.add_argument("--products", type=int)
    parser.add_argument("--no-cluster", action="store_true")
    parser.add_argument("--path", type=Path, help="keep the database here (default: temporary)")
    args = parser.parse_args()
    embedder = None
    if args.quick:
        from vector.embed import HashEmbedder
        embedder = HashEmbedder()
    products = args.products or (200 if args.quick else 2000)
    with (nullcontext(str(args.path)) if args.path else TemporaryDirectory()) as root:
        report = run(Path(root), products, embedder, with_cluster=not args.no_cluster)
    print(json.dumps(report, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
