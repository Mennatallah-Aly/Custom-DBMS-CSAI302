"""Lock manager compatibility, deadlock detection and concurrent-update tests."""

import tempfile
import threading
import time
import unittest
from pathlib import Path

from transactions import Database, LockManager
from transactions.errors import DeadlockError, LockTimeoutError


class LockManagerTests(unittest.TestCase):
    def test_shared_exclusive_compatibility_and_upgrade(self):
        lm = LockManager()
        lm.acquire(1, "row", "S")
        lm.acquire(2, "row", "S")
        self.assertEqual(lm.held_locks(1), {"row": "S"})
        self.assertEqual(lm.held_locks(2), {"row": "S"})

        with self.assertRaises(LockTimeoutError):
            lm.acquire(3, "row", "X", timeout=0.05)
        self.assertEqual(lm.held_locks(3), {})

        # Shared -> exclusive upgrade waits for the other shared holder and
        # keeps the original shared lock if the request times out.
        with self.assertRaises(LockTimeoutError):
            lm.acquire(1, "row", "X", timeout=0.05)
        self.assertEqual(lm.held_locks(1), {"row": "S"})

        self.assertEqual(lm.release_all(2), 1)
        lm.acquire(1, "row", "X", timeout=0.5)
        self.assertEqual(lm.held_locks(1), {"row": "X"})
        with self.assertRaises(LockTimeoutError):
            lm.acquire(3, "row", "S", timeout=0.05)

        self.assertEqual(lm.release_all(1), 1)
        lm.acquire(3, "row", "S", timeout=0.5)
        lm.release_all(3)
        self.assertEqual(lm.held_locks(3), {})

    def test_direct_deadlock_detection_chooses_a_victim_and_releases_it(self):
        lm = LockManager()
        barrier = threading.Barrier(2)
        outcome = {}
        errors = []
        started = threading.Event()

        def worker(txid, first, second):
            try:
                lm.acquire(txid, first, "X", timeout=5)
                barrier.wait(timeout=5)
                started.set()
                lm.acquire(txid, second, "X", timeout=5)
                outcome[txid] = "both"
            except DeadlockError:
                outcome[txid] = "victim"
            except Exception as exc:  # pragma: no cover - diagnostic
                errors.append(exc)
            finally:
                lm.release_all(txid)

        threads = [
            threading.Thread(target=worker, args=(1, "A", "B")),
            threading.Thread(target=worker, args=(2, "B", "A")),
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10)
            self.assertFalse(thread.is_alive(), "deadlock test hung")
        self.assertEqual(errors, [])
        self.assertEqual(sorted(outcome.values()), ["both", "victim"])
        self.assertEqual(lm.stats()["deadlocks_detected"], 1)
        self.assertEqual(len(lm.stats()["victims"]), 1)
        self.assertEqual(lm.wait_for_graph(), {})
        self.assertEqual(lm.held_locks(1), {})
        self.assertEqual(lm.held_locks(2), {})


class ConcurrentUpdateTests(unittest.TestCase):
    def setUp(self):
        self._temp = tempfile.TemporaryDirectory(prefix="m4-locks-")
        self.addCleanup(self._temp.cleanup)
        self.root = Path(self._temp.name)

    def _make_counters(self, name="db"):
        db = Database(self.root / name, default_isolation="READ COMMITTED",
                      lock_timeout=5.0)
        self.addCleanup(self._close_db, db)
        db.create_table("counters", ["id", "value"])
        with db.transaction() as tx:
            self.row_a = tx.insert("counters", (1, 0))
            self.row_b = tx.insert("counters", (2, 0))
        return db

    @staticmethod
    def _close_db(db):
        try:
            db.close()
        except Exception:
            pass

    @staticmethod
    def _increment(row):
        return (row[0], row[1] + 1)

    def test_writer_blocks_reader_mvcc_does_not_block(self):
        db = self._make_counters()
        writer = db.begin("READ COMMITTED")
        try:
            writer.update("counters", self.row_a, {"value": 20})
            started = time.perf_counter()
            with db.transaction("READ COMMITTED") as reader:
                self.assertEqual(reader.get("counters", self.row_a), (1, 0))
            elapsed = time.perf_counter() - started
            self.assertLess(elapsed, 1.0)
        finally:
            writer.rollback()

    def test_waiting_writer_rechecks_latest_committed_row(self):
        db = self._make_counters()
        first = db.begin("READ COMMITTED")
        first.update("counters", self.row_a, {"value": 20})
        outcome = {}

        def second_writer():
            try:
                with db.transaction("READ COMMITTED") as tx:
                    tx.update("counters", self.row_a, self._increment)
                outcome["result"] = "committed"
            except Exception as exc:  # pragma: no cover - diagnostic
                outcome["result"] = f"error:{type(exc).__name__}"

        thread = threading.Thread(target=second_writer)
        thread.start()
        deadline = time.monotonic() + 2.0
        while db.lock_manager.stats()["waits"] < 1 and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertGreaterEqual(db.lock_manager.stats()["waits"], 1)
        first.commit()
        thread.join(timeout=5)
        self.assertFalse(thread.is_alive())
        self.assertEqual(outcome.get("result"), "committed")
        with db.transaction("READ COMMITTED") as check:
            # The second writer saw 20 after waiting, so the result is 21, not 11.
            self.assertEqual(check.get("counters", self.row_a), (1, 21))

    def test_concurrent_increments_are_not_lost(self):
        db = self._make_counters()
        threads_count = 4
        per_thread = 8
        start_barrier = threading.Barrier(threads_count)
        errors = []

        def worker():
            try:
                start_barrier.wait(timeout=5)
                for _ in range(per_thread):
                    with db.transaction("READ COMMITTED") as tx:
                        self.assertTrue(tx.update("counters", self.row_a, self._increment))
            except Exception as exc:  # pragma: no cover - diagnostic
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(threads_count)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)
            self.assertFalse(thread.is_alive(), "increment worker hung")
        self.assertEqual(errors, [])
        with db.transaction("READ COMMITTED") as check:
            self.assertEqual(check.get("counters", self.row_a),
                             (1, threads_count * per_thread))
        stats = db.lock_manager.stats()
        self.assertEqual(stats["active_lock_resources"], 0)
        self.assertEqual(stats["waiting_transactions"], 0)

    def test_engine_deadlock_detection_rolls_back_victim(self):
        db = self._make_counters()
        barrier = threading.Barrier(2)
        outcome = {}
        errors = []

        def worker(name, first_row, second_row):
            try:
                with db.transaction("READ COMMITTED") as tx:
                    self.assertTrue(tx.update("counters", first_row, self._increment))
                    barrier.wait(timeout=5)
                    tx.update("counters", second_row, self._increment)
                outcome[name] = "committed"
            except DeadlockError:
                outcome[name] = "deadlocked"
            except Exception as exc:  # pragma: no cover - diagnostic
                errors.append(exc)

        threads = [
            threading.Thread(target=worker, args=("t1", self.row_a, self.row_b)),
            threading.Thread(target=worker, args=("t2", self.row_b, self.row_a)),
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10)
            self.assertFalse(thread.is_alive(), "deadlock worker hung")

        self.assertEqual(errors, [])
        self.assertEqual(sorted(outcome.values()), ["committed", "deadlocked"])
        stats = db.lock_manager.stats()
        self.assertEqual(stats["deadlocks_detected"], 1)
        self.assertEqual(len(stats["victims"]), 1)
        self.assertEqual(stats["active_lock_resources"], 0)
        self.assertEqual(stats["waiting_transactions"], 0)
        with db.transaction("READ COMMITTED") as check:
            # The winner incremented both counters; the victim's first update
            # was undone before the winner could touch it.
            self.assertEqual(check.scan("counters"), [
                (self.row_a, (1, 1)),
                (self.row_b, (2, 1)),
            ])


if __name__ == "__main__":
    unittest.main()
