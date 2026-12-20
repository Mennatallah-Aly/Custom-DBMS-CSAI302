"""Course measurement protocol: declared environment, warm-up, N measured runs, median and p95."""

import csv
import os
import platform
import statistics
import sys
import time
from pathlib import Path


def environment(seed: int, dataset: str, concurrency: int = 1) -> dict:
    return {
        "machine": platform.processor() or platform.machine(),
        "cpus": os.cpu_count(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "seed": seed,
        "dataset": dataset,
        "concurrency": concurrency,
        "command": " ".join([Path(sys.executable).name] + sys.argv),
    }


def timed(function, runs: int = 5, warmup: int = 1) -> tuple[object, list[float]]:
    """Return the last result and `runs` timings in ms, after `warmup` unmeasured calls."""
    for _ in range(warmup):
        function()
    times, result = [], None
    for _ in range(runs):
        started = time.perf_counter_ns()
        result = function()
        times.append((time.perf_counter_ns() - started) / 1e6)
    return result, times


def summary(times: list[float]) -> dict:
    ordered = sorted(times)
    p95 = ordered[min(len(ordered) - 1, max(0, round(0.95 * len(ordered)) - 1))]
    return {"median_ms": statistics.median(ordered), "p95_ms": p95,
            "mean_ms": statistics.fmean(ordered),
            "sd_ms": statistics.stdev(ordered) if len(ordered) > 1 else 0.0}


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
