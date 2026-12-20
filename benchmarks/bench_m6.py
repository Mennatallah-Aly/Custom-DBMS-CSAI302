"""M6 benchmarks for the integrated database (Warehouse domain).

Measures: transaction throughput by thread count, indexed vs full-scan query latency,
scalability with table size, crash-recovery (reopen) time, and read latency after an M5
leader failure (when the distributed package is present).

Run: python -m benchmarks.bench_m6            (sizes 1k/5k/20k products, 5 runs)
     python -m benchmarks.bench_m6 --quick    (small sizes, 2 runs)
"""

import argparse
import importlib.util
import json
import random
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmarks.charts import bar_chart
from benchmarks.protocol import environment, summary, timed, write_csv
from integration import demo, domain
from integration.integrated_db import IntegratedDB


def _load_products(idb, rows, indexed: bool, name: str = "product") -> float:
    started = time.perf_counter()
    idb.create_table(name, domain.SCHEMA["product"], index_on=("category",) if indexed else ())
    domain.insert_rows(idb, name, rows)
    return time.perf_counter() - started


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--runs", type=int)
    parser.add_argument("--seed", type=int, default=302)
    parser.add_argument("--output", type=Path, default=Path("benchmark_results/m6"))
    args = parser.parse_args()
    runs = args.runs or (2 if args.quick else 5)
    # M4 stores one row per page and fsyncs the WAL on each dirty eviction (~5 ms/insert), so sizes stay modest.
    sizes = [500, 2000] if args.quick else [1000, 5000, 20000]
    threads_list = [1, 2, 4] if args.quick else [1, 2, 4, 8]
    out = args.output
    throughput, scaling, recovery, failover = [], [], [], []

    with TemporaryDirectory() as temp:
        root = Path(temp)
        # Transaction throughput: SERIALIZABLE stock transfers from N threads.
        with IntegratedDB(root / "tx") as idb:
            domain.load(idb, domain.generate(sizes[0], args.seed))
            total = demo._total_stock(idb)
            for threads in threads_list:
                result, times = timed(lambda: demo._transactions(idb, threads, 20), runs)
                commits = threads * 20
                throughput.append({"threads": threads, "transfers_per_run": commits,
                                   "tx_per_s_median": round(commits / (summary(times)["median_ms"] / 1000), 1),
                                   "retried_last_run": result["retried"], **summary(times)})
            assert demo._total_stock(idb) == total, "transfers changed total stock"

        # Scalability + indexed vs scan: same rows in an indexed and an unindexed table.
        for n in sizes:
            rows = domain.generate(n, args.seed)["product"]
            with IntegratedDB(root / f"scale{n}") as idb:
                load_s = _load_products(idb, rows, indexed=True)
                _load_products(idb, rows, indexed=False, name="product_scan")
                for table, label in (("product", "index"), ("product_scan", "scan")):
                    found, times = timed(lambda: idb.query(table).filter("category", "==", "outdoor").all(), runs)
                    scaling.append({"products": n, "access": label, "matches": len(found),
                                    "load_s": round(load_s, 2), **summary(times)})

                # Crash recovery: committed updates + one in-flight loser, then time the reopen.
                rng = random.Random(args.seed)
                ids = [row[0] for row in idb.query("product").select("row_id").all()]
                for run in range(runs):
                    with idb.transaction() as tx:
                        for row_id in rng.sample(ids, 50):
                            tx.update("product", row_id, {"price": 1.0 + run})
                    loser = idb.db.begin()
                    loser.update("product", ids[0], {"price": -1.0})
                    idb.db.simulate_crash()
                    started = time.perf_counter()
                    idb = IntegratedDB(root / f"scale{n}")
                    reopen_ms = (time.perf_counter() - started) * 1000
                    assert idb.query("product").filter("row_id", "==", ids[0]).all()[0][-1] != -1.0, "loser survived"
                    recovery.append({"products": n, "run": run + 1, "reopen_ms": round(reopen_ms, 1)})
                idb.close()
                print(f"size {n} done")

        # M5: read through IntegratedDB right after the leader fails.
        if importlib.util.find_spec("distributed") is not None:
            from distributed import Cluster, Write
            for nodes in (3, 5):
                for run in range(runs):
                    with Cluster(root / f"cluster{nodes}_{run}", nodes=nodes, shards=3, replicas=2,
                                 dimension=2) as cluster, IntegratedDB(root / f"c{nodes}_{run}", cluster=cluster) as idb:
                        cluster.transact([Write(f"k{i}", str(i)) for i in range(20)])
                        cluster.stop_node(cluster.leader)
                        started = time.perf_counter()
                        rows = idb.query("cluster").all()
                        failover.append({"nodes": nodes, "run": run + 1, "rows": len(rows),
                                         "read_after_leader_failure_ms": round((time.perf_counter() - started) * 1000, 1)})

    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "m6_throughput.csv", throughput)
    write_csv(out / "m6_scaling.csv", scaling)
    write_csv(out / "m6_recovery.csv", recovery)
    write_csv(out / "m6_failover.csv", failover)
    (out / "m6_environment.json").write_text(json.dumps(
        environment(args.seed, f"warehouse domain, sizes {sizes}", max(threads_list)), indent=2))
    bar_chart(out / "m6_throughput.svg", "Stock-transfer transactions (per run)", "ms",
              [(f"{r['threads']} threads", r["mean_ms"], r["sd_ms"]) for r in throughput])
    bar_chart(out / "m6_index_vs_scan.svg", "category == 'outdoor' query", "ms",
              [(f"{r['products']} {r['access']}", r["mean_ms"], r["sd_ms"]) for r in scaling])
    by_size = {}
    for row in recovery:
        by_size.setdefault(row["products"], []).append(row["reopen_ms"])
    bar_chart(out / "m6_recovery.svg", "Reopen after crash (WAL recovery + index rebuild)", "ms",
              [(f"{n} products", summary(v)["mean_ms"], summary(v)["sd_ms"]) for n, v in by_size.items()])
    print(json.dumps({"throughput": throughput, "scaling": scaling, "failover": failover}, indent=2, default=str))


if __name__ == "__main__":
    main()
