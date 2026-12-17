"""Milestone 4 benchmarks: MVCC concurrency, deadlocks and ARIES recovery.

Run from the repository root:
    python -m benchmarks.bench_m4

The script produces reproducible raw and summary CSVs plus portable SVG charts
(and PNG charts when Matplotlib is installed) under ``benchmark_results/m4``.

Measured scenarios
------------------
1. Concurrent increments of one row at READ COMMITTED, REPEATABLE READ and
   SERIALIZABLE with 1, 2 and 4 threads.  Each transaction uses an atomic
   update callback under an exclusive row lock; serialization failures are
   retried.  Reported: throughput, successful-transaction latency, abort rate
   and final-value correctness (no lost updates).
2. Repeated two-row deadlock cycles under READ COMMITTED.  Reported: cycles per
   second, detection latency percentiles, detected deadlocks and final values
   (the victim's partial update must be undone).
3. ARIES recovery duration for no-checkpoint and with-checkpoint workloads with
   growing WAL/redo/undo work.  Every recovery is verified against the exact
   expected table values.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import random
import statistics
import sys
import threading
import time
from pathlib import Path
from tempfile import TemporaryDirectory

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from benchmarks.charts import bar_chart
from transactions import Database
from transactions.errors import DeadlockError, SerializationFailure

ISOLATIONS = ("READ COMMITTED", "REPEATABLE READ", "SERIALIZABLE")
THREAD_COUNTS = (1, 2, 4)
RECOVERY_MODES = ("no_checkpoint", "with_checkpoint")
RECOVERY_CONFIGS = (  # (winner updates, loser updates)
    (40, 4),
    (160, 16),
    (320, 32),
)
RECOVERY_ROWS = 40
DEFAULT_REPEATS = 5
SEED = 302


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * percentile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _increment(row):
    return (row[0], row[1] + 1)


# ---------------------------------------------------------------------------
# 1. Concurrent increment workload
# ---------------------------------------------------------------------------
def run_concurrency_once(level: str, threads: int, iterations: int,
                         seed: int) -> dict:
    with TemporaryDirectory(prefix="m4-conc-") as folder:
        db_path = Path(folder) / "db"
        db = Database(db_path, default_isolation="READ COMMITTED",
                      pool_size=64, lock_timeout=10.0)
        try:
            db.create_table("counter", ["id", "value"])
            with db.transaction() as tx:
                row_id = tx.insert("counter", (1, 0))

            barrier = threading.Barrier(threads + 1)
            latencies: list[float] = []
            lat_lock = threading.Lock()
            errors: list[BaseException] = []
            aborted = [0]

            def worker(worker_index: int):
                rng = random.Random(seed + worker_index * 7919)
                succeeded = 0
                attempts = 0
                max_attempts = iterations * 200
                try:
                    barrier.wait(timeout=10)
                    while succeeded < iterations:
                        attempts += 1
                        if attempts > max_attempts:
                            raise RuntimeError("retry limit exceeded")
                        started = time.perf_counter_ns()
                        try:
                            with db.transaction(level) as tx:
                                tx.update("counter", row_id, _increment)
                        except (SerializationFailure, DeadlockError):
                            aborted[0] += 1
                            # Small deterministic jitter avoids synchronized
                            # retry storms under SERIALIZABLE.
                            time.sleep(rng.random() * 0.0005)
                            continue
                        elapsed_ms = (time.perf_counter_ns() - started) / 1_000_000.0
                        with lat_lock:
                            latencies.append(elapsed_ms)
                        succeeded += 1
                except BaseException as exc:  # pragma: no cover - diagnostic
                    errors.append(exc)

            thread_objs = [threading.Thread(target=worker, args=(i,))
                           for i in range(threads)]
            for thread in thread_objs:
                thread.start()
            barrier.wait(timeout=10)
            started_wall = time.perf_counter()
            for thread in thread_objs:
                thread.join(timeout=60)
            wall_seconds = time.perf_counter() - started_wall
            if any(thread.is_alive() for thread in thread_objs):
                raise RuntimeError("concurrency worker hung")
            if errors:
                raise errors[0]

            with db.transaction("READ COMMITTED") as checker:
                final_value = checker.get("counter", row_id)[1]
            expected = threads * iterations
            successful = len(latencies)
            aborted_count = aborted[0]
            attempts_total = successful + aborted_count
            return {
                "isolation": level,
                "threads": threads,
                "iterations_per_thread": iterations,
                "successful_tx": successful,
                "aborted_tx": aborted_count,
                "abort_rate_pct": 100.0 * aborted_count / attempts_total if attempts_total else 0.0,
                "wall_seconds": wall_seconds,
                "throughput_tps": successful / wall_seconds if wall_seconds > 0 else 0.0,
                "latency_mean_ms": statistics.fmean(latencies) if latencies else 0.0,
                "latency_p50_ms": _percentile(latencies, 0.50),
                "latency_p95_ms": _percentile(latencies, 0.95),
                "expected_value": expected,
                "final_value": final_value,
                "correct": final_value == expected,
            }
        finally:
            db.close()


# ---------------------------------------------------------------------------
# 2. Deadlock detection workload
# ---------------------------------------------------------------------------
def run_deadlock_once(cycles: int, seed: int) -> dict:
    with TemporaryDirectory(prefix="m4-deadlock-") as folder:
        db = Database(Path(folder) / "db", default_isolation="READ COMMITTED",
                      lock_timeout=10.0)
        try:
            db.create_table("counters", ["id", "value"])
            with db.transaction() as tx:
                row_a = tx.insert("counters", (1, 0))
                row_b = tx.insert("counters", (2, 0))

            cycle_times_ms: list[float] = []
            verified = 0
            for cycle in range(cycles):
                barrier = threading.Barrier(2)
                outcome: list[str] = []
                outcome_lock = threading.Lock()
                errors: list[BaseException] = []

                def worker(first, second):
                    try:
                        with db.transaction("READ COMMITTED") as tx:
                            tx.update("counters", first, _increment)
                            barrier.wait(timeout=5)
                            tx.update("counters", second, _increment)
                        result = "committed"
                    except DeadlockError:
                        result = "deadlocked"
                    except BaseException as exc:  # pragma: no cover - diagnostic
                        errors.append(exc)
                        result = "error"
                    with outcome_lock:
                        outcome.append(result)

                started = time.perf_counter()
                threads = [
                    threading.Thread(target=worker, args=(row_a, row_b)),
                    threading.Thread(target=worker, args=(row_b, row_a)),
                ]
                for thread in threads:
                    thread.start()
                for thread in threads:
                    thread.join(timeout=10)
                cycle_times_ms.append((time.perf_counter() - started) * 1000.0)
                if any(thread.is_alive() for thread in threads):
                    raise RuntimeError("deadlock worker hung")
                if errors:
                    raise errors[0]
                if sorted(outcome) == ["committed", "deadlocked"]:
                    verified += 1

            with db.transaction("READ COMMITTED") as checker:
                final_rows = checker.scan("counters")
            expected = [(row_a, (1, cycles)), (row_b, (2, cycles))]
            stats = db.lock_manager.stats()
            total_wall = sum(cycle_times_ms) / 1000.0
            return {
                "cycles": cycles,
                "verified_cycles": verified,
                "deadlocks_detected": stats["deadlocks_detected"],
                "victims": len(stats["victims"]),
                "total_wall_ms": sum(cycle_times_ms),
                "cycles_per_second": cycles / total_wall if total_wall > 0 else 0.0,
                "cycle_mean_ms": statistics.fmean(cycle_times_ms),
                "cycle_p50_ms": _percentile(cycle_times_ms, 0.50),
                "cycle_p95_ms": _percentile(cycle_times_ms, 0.95),
                "final_rows": json.dumps(final_rows),
                "correct": final_rows == expected and verified == cycles,
            }
        finally:
            db.close()


# ---------------------------------------------------------------------------
# 3. ARIES recovery duration
# ---------------------------------------------------------------------------
def run_recovery_once(mode: str, winner_updates: int, loser_updates: int,
                      rows: int = RECOVERY_ROWS) -> dict:
    with TemporaryDirectory(prefix="m4-rec-") as folder:
        db_path = Path(folder) / "db"
        db = Database(db_path, default_isolation="READ COMMITTED",
                      pool_size=max(64, rows + 10))
        try:
            db.create_table("data", ["id", "value"])
            with db.transaction() as tx:
                for i in range(rows):
                    tx.insert("data", (i + 1, 0))
            with db.transaction() as tx:
                for i in range(winner_updates):
                    tx.update("data", i % rows, _increment)
            checkpoint_lsn = None
            if mode == "with_checkpoint":
                checkpoint_lsn = db.checkpoint()

            loser = db.begin("READ COMMITTED")
            loser_txid = loser.txid
            for i in range(loser_updates):
                loser.update("data", i % rows, _increment)
            # No commit and no clean close: lose dirty buffer frames, keep WAL.
            db.simulate_crash()
            wal_bytes = (db_path / "wal.log").stat().st_size

            started = time.perf_counter()
            reopened = Database(db_path, default_isolation="READ COMMITTED",
                                pool_size=64)
            recovery_ms = (time.perf_counter() - started) * 1000.0
            try:
                stats = reopened.recovery_stats
                with reopened.transaction("READ COMMITTED") as checker:
                    final_rows = checker.scan("data")
                base = winner_updates // rows
                extra = winner_updates % rows
                expected = [
                    (i, (i + 1, base + (1 if i < extra else 0)))
                    for i in range(rows)
                ]
                return {
                    "mode": mode,
                    "rows": rows,
                    "winner_updates": winner_updates,
                    "loser_updates": loser_updates,
                    "wal_bytes": wal_bytes,
                    "wal_mib": wal_bytes / (1024.0 * 1024.0),
                    "recovery_ms": recovery_ms,
                    "records_analyzed": stats["phases"]["analysis"]["records_analyzed"],
                    "dirty_pages": stats["phases"]["analysis"]["dirty_pages"],
                    "losers": len(stats["losers"]),
                    "winners": len(stats["winners"]),
                    "redo_applied": stats["phases"]["redo"]["applied"],
                    "redo_skipped": stats["phases"]["redo"]["skipped"],
                    "undo_clrs": stats["phases"]["undo"]["clrs_written"],
                    "losers_undone": stats["phases"]["undo"]["losers_undone"],
                    "checkpoint_used": stats["checkpoint_used"],
                    "loser_in_losers": loser_txid in stats["losers"],
                    "checkpoint_lsn": checkpoint_lsn,
                    "correct": final_rows == expected,
                }
            finally:
                reopened.close()
        finally:
            try:
                db.close()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Aggregation / output helpers
# ---------------------------------------------------------------------------
def _aggregate(rows: list[dict], keys: list[str], metrics: list[str]) -> list[dict]:
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        group_key = tuple(row[k] for k in keys)
        groups.setdefault(group_key, []).append(row)
    result = []
    for group_key, items in groups.items():
        summary = dict(zip(keys, group_key))
        summary["runs"] = len(items)
        for metric in metrics:
            values = [float(item[metric]) for item in items]
            summary[f"{metric}_mean"] = statistics.fmean(values)
            summary[f"{metric}_std"] = statistics.stdev(values) if len(values) > 1 else 0.0
            summary[f"{metric}_median"] = statistics.median(values)
        result.append(summary)
    return result


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _plot_bars(output: Path, name: str, title: str, unit: str,
               series: list[tuple[str, float, float]]) -> bool:
    """Write a portable SVG bar chart and optionally a Matplotlib PNG."""
    bar_chart(output / f"{name}.svg", title, unit, series)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return False
    labels = [label for label, _, _ in series]
    means = [mean for _, mean, _ in series]
    errors = [sd for _, _, sd in series]
    figure, axis = plt.subplots(figsize=(max(7, len(labels) * 0.8), 4.2))
    axis.bar(labels, means, yerr=errors, capsize=3, color="#348096")
    axis.set_title(title)
    axis.set_ylabel(unit)
    axis.grid(axis="y", alpha=0.3)
    axis.tick_params(axis="x", rotation=35)
    figure.tight_layout()
    figure.savefig(output / f"{name}.png", dpi=130)
    plt.close(figure)
    return True


def _warm_up() -> None:
    with TemporaryDirectory(prefix="m4-warm-") as folder:
        db_path = Path(folder) / "db"
        db = Database(db_path, default_isolation="READ COMMITTED", pool_size=16)
        try:
            db.create_table("warm", ["id", "value"])
            with db.transaction() as tx:
                row_id = tx.insert("warm", (1, 0))
            for _ in range(3):
                with db.transaction("READ COMMITTED") as tx:
                    tx.update("warm", row_id, _increment)
            aborted = db.begin("READ COMMITTED")
            aborted.update("warm", row_id, _increment)
            aborted.rollback()
            db.checkpoint()
        finally:
            db.close()
        reopened = Database(db_path, default_isolation="READ COMMITTED")
        reopened.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Milestone 4 MVCC/lock/recovery benchmarks.")
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS,
                        help="Measured repetitions per configuration (default: 5).")
    parser.add_argument("--iterations", type=int, default=10,
                        help="Successful increments per thread (default: 10).")
    parser.add_argument("--deadlock-cycles", type=int, default=8,
                        help="Deadlock cycles per repetition (default: 8).")
    parser.add_argument("--seed", type=int, default=SEED, help="Random seed (default: 302).")
    parser.add_argument("--output", type=Path, default=Path("benchmark_results/m4"),
                        help="Output directory (default: benchmark_results/m4).")
    parser.add_argument("--skip-warmup", action="store_true", help="Skip the warm-up phase.")
    args = parser.parse_args()
    if args.repeats < 1 or args.iterations < 1 or args.deadlock_cycles < 1:
        parser.error("--repeats, --iterations and --deadlock-cycles must be positive")
    args.output.mkdir(parents=True, exist_ok=True)

    if not args.skip_warmup:
        _warm_up()

    raw_concurrency: list[dict] = []
    raw_deadlock: list[dict] = []
    raw_recovery: list[dict] = []

    for repeat in range(1, args.repeats + 1):
        for iso_index, level in enumerate(ISOLATIONS):
            for thread_index, threads in enumerate(THREAD_COUNTS):
                row = run_concurrency_once(
                    level, threads, args.iterations,
                    args.seed + repeat * 1009 + iso_index * 97 + thread_index * 13,
                )
                row["repeat"] = repeat
                raw_concurrency.append(row)
                print(f"[M4] concurrency run {repeat}/{args.repeats} "
                      f"{level:14s} threads={threads} "
                      f"tps={row['throughput_tps']:8.2f} "
                      f"abort={row['abort_rate_pct']:6.2f}% "
                      f"p95={row['latency_p95_ms']:7.3f} ms "
                      f"correct={row['correct']}")

        deadlock_row = run_deadlock_once(
            args.deadlock_cycles,
            args.seed + repeat * 2017,
        )
        deadlock_row["repeat"] = repeat
        raw_deadlock.append(deadlock_row)
        print(f"[M4] deadlock run {repeat}/{args.repeats} "
              f"cycles={deadlock_row['cycles']} "
              f"detected={deadlock_row['deadlocks_detected']} "
              f"cycles/s={deadlock_row['cycles_per_second']:7.2f} "
              f"p95={deadlock_row['cycle_p95_ms']:7.2f} ms "
              f"correct={deadlock_row['correct']}")

        for mode_index, mode in enumerate(RECOVERY_MODES):
            for config_index, (winners, losers) in enumerate(RECOVERY_CONFIGS):
                recovery_row = run_recovery_once(mode, winners, losers)
                recovery_row["repeat"] = repeat
                raw_recovery.append(recovery_row)
                print(f"[M4] recovery run {repeat}/{args.repeats} "
                      f"{mode:15s} W={winners:3d} L={losers:2d} "
                      f"wal={recovery_row['wal_mib']:5.2f} MiB "
                      f"time={recovery_row['recovery_ms']:8.2f} ms "
                      f"redo={recovery_row['redo_applied']:3d} "
                      f"clrs={recovery_row['undo_clrs']:2d} "
                      f"correct={recovery_row['correct']}")

    conc_summary = _aggregate(
        raw_concurrency, ["isolation", "threads"],
        ["throughput_tps", "abort_rate_pct", "latency_mean_ms",
         "latency_p50_ms", "latency_p95_ms", "wall_seconds"],
    )
    deadlock_summary = _aggregate(
        raw_deadlock, ["cycles"],
        ["cycles_per_second", "cycle_mean_ms", "cycle_p50_ms",
         "cycle_p95_ms", "deadlocks_detected"],
    )
    recovery_summary = _aggregate(
        raw_recovery, ["mode", "rows", "winner_updates", "loser_updates"],
        ["wal_mib", "recovery_ms", "redo_applied", "redo_skipped",
         "undo_clrs", "records_analyzed"],
    )

    _write_csv(args.output / "m4_concurrency_raw.csv", raw_concurrency)
    _write_csv(args.output / "m4_concurrency_summary.csv", conc_summary)
    _write_csv(args.output / "m4_deadlock_raw.csv", raw_deadlock)
    _write_csv(args.output / "m4_deadlock_summary.csv", deadlock_summary)
    _write_csv(args.output / "m4_recovery_raw.csv", raw_recovery)
    _write_csv(args.output / "m4_recovery_summary.csv", recovery_summary)

    plots = []
    if _plot_bars(
        args.output, "m4_concurrency_throughput",
        "M4 MVCC: concurrent increment throughput",
        "Successful transactions per second (mean +/- 1 SD)",
        [
            (f"{row['isolation'].replace('READ ', '')} / {row['threads']}T",
             row["throughput_tps_mean"], row["throughput_tps_std"])
            for row in conc_summary
        ],
    ):
        plots.append("m4_concurrency_throughput.png")
    if _plot_bars(
        args.output, "m4_concurrency_abort_rate",
        "M4 MVCC: serialization-failure abort rate",
        "Aborted attempts / all attempts, percent (mean +/- 1 SD)",
        [
            (f"{row['isolation'].replace('READ ', '')} / {row['threads']}T",
             row["abort_rate_pct_mean"], row["abort_rate_pct_std"])
            for row in conc_summary
        ],
    ):
        plots.append("m4_concurrency_abort_rate.png")
    if _plot_bars(
        args.output, "m4_recovery_ms",
        "M4 ARIES: crash recovery duration",
        "Reopen recovery time, ms (mean +/- 1 SD)",
        [
            (f"{'ckpt' if row['mode'] == 'with_checkpoint' else 'no-ckpt'} "
             f"W{row['winner_updates']}/L{row['loser_updates']}",
             row["recovery_ms_mean"], row["recovery_ms_std"])
            for row in recovery_summary
        ],
    ):
        plots.append("m4_recovery_ms.png")
    plots.extend(["m4_concurrency_throughput.svg", "m4_concurrency_abort_rate.svg",
                  "m4_recovery_ms.svg"])

    status = {
        "milestone": "M4 Transaction and Recovery System",
        "seed": args.seed,
        "repeats": args.repeats,
        "warm_up": not args.skip_warmup,
        "iterations_per_thread": args.iterations,
        "thread_counts": list(THREAD_COUNTS),
        "isolation_levels": list(ISOLATIONS),
        "deadlock_cycles_per_run": args.deadlock_cycles,
        "recovery_rows": RECOVERY_ROWS,
        "recovery_configs": [
            {"winner_updates": w, "loser_updates": l} for w, l in RECOVERY_CONFIGS
        ],
        "recovery_modes": list(RECOVERY_MODES),
        "python": platform.python_version(),
        "os": platform.platform(),
        "processor": platform.processor(),
        "plots_created": plots,
        "all_correct": (
            all(row["correct"] for row in raw_concurrency)
            and all(row["correct"] for row in raw_deadlock)
            and all(row["correct"] for row in raw_recovery)
        ),
        "methodology_notes": [
            "Each concurrency run uses a fresh temporary database and one row; every thread commits a fixed number of successful increments using an atomic update callback under a row X lock.",
            "Serialization failures and deadlock victims are retried; abort_rate_pct = aborted attempts / (successful + aborted).",
            "Latency percentiles cover successful transactions only; throughput counts successful commits over the barrier-to-join wall time including fsync'd commits.",
            "Deadlock cycles use two threads that lock two rows in opposite order; one transaction must be detected as victim and fully rolled back.",
            "Recovery runs lose all dirty buffer frames via simulated process crash; WAL records survive. The no_checkpoint case exercises full redo+undo; the with_checkpoint case flushes data pages and records a checkpoint before the loser updates.",
            "Recovery duration measures reopening Database(path), which includes WAL parsing/validation, analysis, redo, undo and final page flushing, not the crash workload itself.",
        ],
    }
    (args.output / "m4_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")

    print("\n[M4] Results written to:", args.output.resolve())
    print("[M4] All correctness assertions passed:", status["all_correct"])
    return 0 if status["all_correct"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
