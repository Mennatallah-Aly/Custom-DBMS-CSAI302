"""Repeat M5 transactions, reads, exact-vector comparisons and process failures."""

import argparse
from collections import defaultdict
import csv
import json
import math
import os
from pathlib import Path
import platform
import random
import statistics
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from benchmarks.charts import bar_chart
from distributed import Cluster, OutcomeUnknown, Write


LAYOUTS = ((1, 1, 1), (3, 3, 2), (5, 5, 3))
DIMENSION = 8
TOP_K = 5


def time_call(function, *args, **kwargs):
    start = perf_counter_ns()
    result = function(*args, **kwargs)
    return result, (perf_counter_ns() - start) / 1e6


def full_scan(records, vector, k):
    """Independent exhaustive reference over one flat input collection."""
    distances = (
        (math.sqrt(sum((x - y)**2 for x, y in zip(vector, write.vector))), write.key)
        for write in records
    )
    return sorted(distances)[:k]


def benchmark_once(layout, size, operations, queries, seed, warm_up):
    nodes, shards, replicas = layout
    rng = random.Random(seed)
    dataset = [
        Write(f"doc-{i:04d}", f"synthetic-{i}", tuple(rng.uniform(-1, 1) for _ in range(DIMENSION)))
        for i in range(size)
    ]
    query_vectors = [tuple(rng.uniform(-1, 1) for _ in range(DIMENSION)) for _ in range(queries)]
    samples = defaultdict(list)
    first, second = "sku-alpha", "sku-beta-5"
    with TemporaryDirectory(prefix="adb-m5-bench-") as root:
        with Cluster(root, nodes=nodes, shards=shards, replicas=replicas, dimension=DIMENSION) as cluster:
            cluster.transact(dataset)
            cluster.transact([Write(first, "1000"), Write(second, "1000")])
            if warm_up:
                cluster.transact([Write(first, "1000"), Write(second, "1000")])
                cluster.get_many((first, second))
                cluster.search(query_vectors[0], TOP_K)
                full_scan(dataset, query_vectors[0], TOP_K)
            for step in range(1, operations + 1):
                expected = [str(1000 - step), str(1000 + step)]
                _, write_ms = time_call(cluster.transact, [Write(first, expected[0]), Write(second, expected[1])])
                rows, read_ms = time_call(cluster.get_many, (first, second))
                if [row.value for row in rows] != expected:
                    raise RuntimeError("transaction or snapshot returned incorrect inventory")
                samples["write"].append(write_ms)
                samples["read"].append(read_ms)
            for query in query_vectors:
                expected, scan_ms = time_call(full_scan, dataset, query, TOP_K)
                hits, vector_ms = time_call(cluster.search, query, TOP_K)
                if [hit.record.key for hit in hits] != [key for _, key in expected]:
                    raise RuntimeError("sharded nearest neighbors disagree with exhaustive scan")
                if not all(math.isclose(hit.distance, distance, abs_tol=1e-12)
                           for hit, (distance, _) in zip(hits, expected)):
                    raise RuntimeError("vector distance disagrees with the independent baseline")
                samples["vector"].append(vector_ms)
                samples["flat_scan"].append(scan_ms)
            if nodes > 1:
                leader = cluster.leader
                moved = [Write(first, "999"), Write(second, "1001")]
                try:
                    cluster.transact(moved, request_id="crash-test", crash_after_decision=True)
                except OutcomeUnknown:
                    pass
                else:
                    raise RuntimeError("leader crash did not happen")
                recovered, recovery_ms = time_call(cluster.get_many, (first, second))
                if cluster.leader == leader or [row.value for row in recovered] != ["999", "1001"]:
                    raise RuntimeError("the successor did not recover the committed batch")
                samples["failover"].append(recovery_ms)

                def catch_up():
                    cluster.start_node(leader)
                    cluster.get_many((first, second))
                    return cluster.status()["nodes"]

                progress, catch_up_ms = time_call(catch_up)
                if len(progress) != nodes or len({peer["applied"] for peer in progress.values()}) != 1:
                    raise RuntimeError("the restarted replica did not catch up")
                samples["restart_and_catch_up"].append(catch_up_ms)
    return samples


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def p95(values):
    return sorted(values)[math.ceil(0.95 * len(values)) - 1]


def summarize(groups):
    rows = []
    for (nodes, shards, replicas, metric), runs in sorted(groups.items()):
        means = [statistics.mean(samples) for samples in runs]
        rates = [1000 * len(samples) / sum(samples) for samples in runs]
        rows.append({
            "nodes": nodes,
            "shards": shards,
            "replicas": replicas,
            "metric": metric,
            "repeats": len(runs),
            "samples": sum(map(len, runs)),
            "mean_ms": round(statistics.mean(means), 6),
            "stdev_run_mean_ms": round(statistics.stdev(means), 6) if len(runs) > 1 else 0,
            "mean_run_median_ms": round(statistics.mean(statistics.median(run) for run in runs), 6),
            "mean_run_p95_ms": round(statistics.mean(map(p95, runs)), 6),
            "mean_ops_per_second": round(statistics.mean(rates), 6),
            "stdev_ops_per_second": round(statistics.stdev(rates), 6) if len(runs) > 1 else 0,
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("benchmark_results/m5"))
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--rows", type=int, default=96)
    parser.add_argument("--operations", type=int, default=24)
    parser.add_argument("--queries", type=int, default=8)
    parser.add_argument("--seed", type=int, default=302)
    parser.add_argument("--skip-warmup", action="store_true")
    args = parser.parse_args()
    if min(args.repeats, args.rows, args.operations, args.queries) < 1:
        parser.error("all workload sizes and repetitions must be positive")

    raw = []
    grouped = defaultdict(list)
    for layout in LAYOUTS:
        nodes, shards, replicas = layout
        for repeat in range(1, args.repeats + 1):
            seed = args.seed + repeat - 1
            observations = benchmark_once(layout, args.rows, args.operations, args.queries,
                                          seed, not args.skip_warmup)
            for metric, samples in observations.items():
                grouped[(*layout, metric)].append(samples)
                raw.extend({
                    "nodes": nodes, "shards": shards, "replicas": replicas,
                    "repeat": repeat, "seed": seed, "metric": metric, "sample": sample,
                    "latency_ms": round(latency, 6), "correct": True,
                } for sample, latency in enumerate(samples, 1))
            print(f"[M5] {nodes} node(s), {shards} shard(s), run {repeat}/{args.repeats}: "
                  f"{sum(map(len, observations.values()))} passing samples", flush=True)

    args.output.mkdir(parents=True, exist_ok=True)
    summary = summarize(grouped)
    write_csv(args.output / "m5_raw.csv", raw)
    write_csv(args.output / "m5_summary.csv", summary)

    plots = (
        ("m5_write_latency.svg", "M5 two-key commit", "Milliseconds",
         ("write",), "mean_ms", "stdev_run_mean_ms"),
        ("m5_write_throughput.svg", "M5 two-key commit throughput", "Committed transactions per second",
         ("write",), "mean_ops_per_second", "stdev_ops_per_second"),
        ("m5_vector_latency.svg", "M5 exact top-k and flat reference", "Milliseconds",
         ("vector", "flat_scan"), "mean_ms", "stdev_run_mean_ms"),
        ("m5_failover.svg", "M5 process failure and recovery", "Milliseconds",
         ("failover", "restart_and_catch_up"), "mean_ms", "stdev_run_mean_ms"),
    )
    labels = {"write": "commit", "vector": "sharded", "flat_scan": "flat scan",
              "failover": "new leader", "restart_and_catch_up": "catch-up"}
    for name, title, unit, metrics, mean, deviation in plots:
        series = [
            (f"{row['nodes']}N/{row['shards']}S {labels[row['metric']]}", row[mean], row[deviation])
            for row in summary if row["metric"] in metrics
        ]
        bar_chart(args.output / name, title, unit, series)
    status = {
        "python": platform.python_version(),
        "os": platform.platform(),
        "processor": platform.processor(),
        "logical_cpus": os.cpu_count(),
        "nodes": "spawned processes on one machine, with directed pipes and independent storage directories",
        "layouts": [{"nodes": n, "shards": s, "replicas": r} for n, s, r in LAYOUTS],
        "clients": 1,
        "seed_first": args.seed,
        "rows": args.rows,
        "dimensions": DIMENSION,
        "queries_per_run": args.queries,
        "transactions_and_reads_per_run": args.operations,
        "top_k": TOP_K,
        "repeats_per_layout": args.repeats,
        "warm_up": not args.skip_warmup,
        "samples": len(raw),
        "all_correct": True,
        "plots": [row[0] for row in plots],
    }
    (args.output / "m5_status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
