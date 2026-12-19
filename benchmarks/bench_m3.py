"""Milestone 3 query engine benchmark.

Run from the repository root:
    python -m benchmarks.bench_m3
"""

import argparse
import csv
import json
import platform
import statistics
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from query.catalog import Catalog
from query.engine import QueryEngine
from storage.layouts import RowLayout


COLUMNS = ("id", "join_key", "value")
JOIN_ALGORITHMS = ("nested_loop", "hash", "vectorized")


def make_row(row_id, rows):
    return (row_id, row_id % max(1, rows // 10), row_id * 10)


def mean(values):
    return statistics.fmean(values) if values else 0.0


def measure(function, repeats):
    times = []
    result = None
    for _ in range(repeats):
        started = time.perf_counter_ns()
        result = function()
        times.append((time.perf_counter_ns() - started) / 1_000_000)
    return result, times


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def run_benchmark(rows, repeats, output):
    raw_results = []

    with TemporaryDirectory(prefix="custom_dbms_m3_") as temp:
        root = Path(temp)

        with RowLayout(root / "left.db", COLUMNS) as left:
            with RowLayout(root / "right.db", COLUMNS) as right:
                for row_id in range(rows):
                    left.insert(make_row(row_id, rows))
                    right.insert(make_row(row_id, rows))

                left.flush()
                right.flush()

                catalog = Catalog()
                catalog.register_table("left_table", left)
                catalog.register_table("right_table", right)
                engine = QueryEngine(catalog)

                # SELECT correctness and timing.
                select_call = lambda: engine.select(
                    "left_table",
                    columns=["id", "value"],
                    filter_conditions=[("id", ">=", rows // 2)],
                    batch_size=128,
                )

                expected_select = [
                    (i, i * 10) for i in range(rows // 2, rows)
                ]
                actual_select, _ = measure(select_call, 1)
                select_plan_text = engine.last_query_plan.visualize()

                if actual_select != expected_select:
                    raise AssertionError("SELECT returned incorrect results")

                _, select_times = measure(select_call, repeats)

                for run_number, elapsed_ms in enumerate(select_times, start=1):
                    raw_results.append({
                        "operation": "SELECT_filter_project",
                        "algorithm": "vectorized_filter",
                        "rows_per_table": rows,
                        "result_rows": len(actual_select),
                        "run": run_number,
                        "elapsed_ms": elapsed_ms,
                    })

                # JOIN correctness: all algorithms must return identical rows.
                expected_join = None
                join_results = {}

                for algorithm in JOIN_ALGORITHMS:
                    result = engine.join(
                        "left_table",
                        "right_table",
                        "join_key",
                        "join_key",
                        algorithm=algorithm,
                    )

                    if expected_join is None:
                        expected_join = result
                    elif result != expected_join:
                        raise AssertionError(
                            f"{algorithm} JOIN differs from the reference result"
                        )

                    join_results[algorithm] = result

                # Warm-up before collecting timing measurements.
                for algorithm in JOIN_ALGORITHMS:
                    engine.join(
                        "left_table", "right_table",
                        "join_key", "join_key",
                        algorithm=algorithm,
                    )

                for algorithm in JOIN_ALGORITHMS:
                    call = lambda a=algorithm: engine.join(
                        "left_table", "right_table",
                        "join_key", "join_key",
                        algorithm=a,
                    )

                    result, times = measure(call, repeats)

                    if result != expected_join:
                        raise AssertionError(
                            f"{algorithm} JOIN correctness check failed"
                        )

                    for run_number, elapsed_ms in enumerate(times, start=1):
                        raw_results.append({
                            "operation": "JOIN",
                            "algorithm": algorithm,
                            "rows_per_table": rows,
                            "result_rows": len(result),
                            "run": run_number,
                            "elapsed_ms": elapsed_ms,
                        })

                # Measure and verify automatic optimizer selection.
                auto_result, auto_times = measure(
                    lambda: engine.join(
                        "left_table", "right_table",
                        "join_key", "join_key",
                        algorithm="auto",
                    ),
                    repeats,
                )

                if auto_result != expected_join:
                    raise AssertionError("Optimizer JOIN result is incorrect")

                selected_algorithm = engine.last_join_plan.algorithm

                for run_number, elapsed_ms in enumerate(auto_times, start=1):
                    raw_results.append({
                        "operation": "JOIN",
                        "algorithm": "auto",
                        "rows_per_table": rows,
                        "result_rows": len(auto_result),
                        "run": run_number,
                        "elapsed_ms": elapsed_ms,
                    })

                join_plan_text = engine.last_query_plan.visualize()

                plan_text = (
                    "SELECT PLAN\n"
                    + select_plan_text
                    + "\n\nOPTIMIZER JOIN PLAN\n"
                    + join_plan_text
                    + f"\nSelected algorithm: {selected_algorithm}\n"
                    + f"Estimated cost: {engine.last_join_plan.estimated_cost}\n"
                )

                output.mkdir(parents=True, exist_ok=True)
                (output / "m3_query_plans.txt").write_text(
                    plan_text, encoding="utf-8"
                )

    write_csv(output / "m3_raw_results.csv", raw_results)

    summary = []
    for operation in sorted(set(row["operation"] for row in raw_results)):
        algorithms = sorted({
            row["algorithm"] for row in raw_results
            if row["operation"] == operation
        })
        for algorithm in algorithms:
            values = [
                row["elapsed_ms"] for row in raw_results
                if row["operation"] == operation
                and row["algorithm"] == algorithm
            ]
            summary.append({
                "operation": operation,
                "algorithm": algorithm,
                "runs": len(values),
                "avg_ms": mean(values),
                "stddev_ms": (
                    statistics.stdev(values) if len(values) > 1 else 0.0
                ),
                "min_ms": min(values),
                "max_ms": max(values),
            })

    write_csv(output / "m3_summary.csv", summary)

    status = {
        "milestone": "M3",
        "rows_per_table": rows,
        "repeats": repeats,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "join_algorithms": list(JOIN_ALGORITHMS),
        "data_type": "Deterministic synthetic benchmark data",
        "correctness": "All SELECT and JOIN result checks passed",
        "optimizer_selected_algorithm": selected_algorithm,
        "join_result_rows": len(expected_join),
        "notes": [
            "Synthetic data; not an official TPC-H dataset.",
            "JOIN timings include result materialization.",
            "All JOIN algorithms are checked against identical expected results.",
            "SELECT timing includes filtering and projection.",
            "Optimizer currently chooses between hash and nested-loop joins.",
        ],
    }

    (output / "m3_status.json").write_text(
        json.dumps(status, indent=2), encoding="utf-8"
    )

    print("\\n[M3] Benchmark completed successfully.")
    print(f"Rows per table: {rows}")
    print(f"JOIN result rows: {len(expected_join)}")
    print(f"Optimizer selected: {selected_algorithm}")
    print("\\nResults:")
    for row in summary:
        print(
            f"{row['operation']:22s} "
            f"{row['algorithm']:18s} "
            f"average={row['avg_ms']:.4f} ms"
        )
    print(f"\\nOutput directory: {output.resolve()}")


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark the custom DBMS M3 query engine."
    )
    parser.add_argument("--rows", type=int, default=500)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("benchmarks/benchmark_results/m3"),
    )
    args = parser.parse_args()

    if args.rows < 10:
        parser.error("--rows must be at least 10")
    if args.repeats < 1:
        parser.error("--repeats must be positive")

    run_benchmark(args.rows, args.repeats, args.output)


if __name__ == "__main__":
    main()
