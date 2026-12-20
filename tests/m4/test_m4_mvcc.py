"""MVCC correctness and isolation-level behavior for Milestone 4."""

import tempfile
import threading
import unittest
from pathlib import Path

from transactions import Database, IsolationLevel
from transactions.errors import SerializationFailure, TransactionAbortedError, TransactionError


class MVCCTests(unittest.TestCase):
    def setUp(self):
        self._temp = tempfile.TemporaryDirectory(prefix="m4-mvcc-")
        self.addCleanup(self._temp.cleanup)
        self.root = Path(self._temp.name)

    def _make_accounts(self, name="db", default_isolation="SERIALIZABLE"):
        db = Database(self.root / name, default_isolation=default_isolation)
        self.addCleanup(self._close_db, db)
        db.create_table("accounts", ["id", "name", "balance"])
        with db.transaction() as tx:
            self.alice = tx.insert("accounts", (1, "Alice", 100))
            self.bob = tx.insert("accounts", (2, "Bob", 50))
        return db

    @staticmethod
    def _close_db(db):
        try:
            db.close()
        except Exception:
            pass

    def test_commit_and_rollback_are_atomic(self):
        db = self._make_accounts()

        with db.transaction() as tx:
            tx.update("accounts", self.alice, {"balance": 90})
            tx.update("accounts", self.bob, {"balance": 60})
            new_id = tx.insert("accounts", (3, "Cara", 70))
            tx.delete("accounts", new_id)
        with db.transaction() as tx:
            self.assertEqual(tx.scan("accounts"), [
                (self.alice, (1, "Alice", 90)),
                (self.bob, (2, "Bob", 60)),
            ])

        tx = db.begin("READ COMMITTED")
        try:
            tx.update("accounts", self.alice, {"balance": 1})
            tx.update("accounts", self.bob, {"balance": 2})
            tx.insert("accounts", (4, "Dana", 3))
            tx.delete("accounts", self.bob)
            tx.rollback()
        finally:
            if tx.state == "ACTIVE":
                tx.rollback()
        self.assertEqual(tx.state, "ABORTED")

        with db.transaction() as check:
            self.assertEqual(check.scan("accounts"), [
                (self.alice, (1, "Alice", 90)),
                (self.bob, (2, "Bob", 60)),
            ])

        with self.assertRaises(RuntimeError):
            with db.transaction() as tx:
                tx.update("accounts", self.alice, {"balance": 1})
                raise RuntimeError("abort this transaction")
        with db.transaction() as check:
            self.assertEqual(check.get("accounts", self.alice), (1, "Alice", 90))

    def test_dirty_read_only_at_read_uncommitted(self):
        db = self._make_accounts(default_isolation="READ COMMITTED")
        writer = db.begin("READ COMMITTED")
        try:
            writer.update("accounts", self.alice, {"balance": 999})
            with db.transaction("READ UNCOMMITTED") as ru:
                self.assertEqual(ru.get("accounts", self.alice), (1, "Alice", 999))
            for level in ("READ COMMITTED", "REPEATABLE READ", "SERIALIZABLE"):
                with db.transaction(level) as reader:
                    self.assertEqual(reader.get("accounts", self.alice),
                                     (1, "Alice", 100), level)
        finally:
            writer.rollback()

        with db.transaction("READ COMMITTED") as reader:
            self.assertEqual(reader.get("accounts", self.alice), (1, "Alice", 100))

    def test_read_uncommitted_sees_dirty_insert_and_scan(self):
        db = Database(self.root / "ru", default_isolation="READ COMMITTED")
        self.addCleanup(db.close)
        db.create_table("items", ["id", "name"])
        writer = db.begin("READ COMMITTED")
        try:
            row_id = writer.insert("items", (1, "draft"))
            with db.transaction("READ UNCOMMITTED") as ru:
                self.assertEqual(ru.scan("items"), [(row_id, (1, "draft"))])
            with db.transaction("READ COMMITTED") as rc:
                self.assertEqual(rc.scan("items"), [])
        finally:
            writer.rollback()
        with db.transaction("READ UNCOMMITTED") as ru:
            self.assertEqual(ru.scan("items"), [])

    def test_read_committed_sees_new_commit_but_repeatable_read_does_not(self):
        db = self._make_accounts(default_isolation="READ COMMITTED")

        rc = db.begin("READ COMMITTED")
        try:
            self.assertEqual(rc.get("accounts", self.alice), (1, "Alice", 100))
            with db.transaction("REPEATABLE READ") as writer:
                writer.update("accounts", self.alice, {"balance": 120})
            self.assertEqual(rc.get("accounts", self.alice), (1, "Alice", 120))
        finally:
            rc.rollback()

        rr = db.begin("REPEATABLE READ")
        try:
            self.assertEqual(rr.get("accounts", self.alice), (1, "Alice", 120))
            with db.transaction("READ COMMITTED") as writer:
                writer.update("accounts", self.alice, {"balance": 140})
            self.assertEqual(rr.get("accounts", self.alice), (1, "Alice", 120))
        finally:
            rr.rollback()
        with db.transaction("READ COMMITTED") as checker:
            self.assertEqual(checker.get("accounts", self.alice), (1, "Alice", 140))

    def test_repeatable_read_first_committer_wins(self):
        db = self._make_accounts()
        tx1 = db.begin("REPEATABLE READ")
        tx2 = db.begin("REPEATABLE READ")
        try:
            self.assertEqual(tx1.get("accounts", self.alice), (1, "Alice", 100))
            self.assertEqual(tx2.get("accounts", self.alice), (1, "Alice", 100))
            self.assertTrue(tx1.update("accounts", self.alice, {"balance": 101}))
            tx1.commit()
            with self.assertRaises(SerializationFailure):
                tx2.update("accounts", self.alice, {"balance": 102})
        finally:
            if tx1.state == "ACTIVE":
                tx1.rollback()
            if tx2.state == "ACTIVE":
                tx2.rollback()
        self.assertEqual(tx2.state, "ABORTED")
        with db.transaction() as check:
            self.assertEqual(check.get("accounts", self.alice), (1, "Alice", 101))

    def test_own_uncommitted_writes_are_visible_and_isolation_errors(self):
        db = self._make_accounts()
        with db.transaction() as tx:
            row_id = tx.insert("accounts", (9, "Temporary", 5))
            self.assertEqual(tx.get("accounts", row_id), (9, "Temporary", 5))
            self.assertTrue(tx.update("accounts", row_id, {"balance": 6}))
            self.assertEqual(tx.get("accounts", row_id), (9, "Temporary", 6))
            self.assertTrue(tx.delete("accounts", row_id))
            self.assertIsNone(tx.get("accounts", row_id))
            self.assertFalse(tx.delete("accounts", row_id))
        with db.transaction() as check:
            self.assertIsNone(check.get("accounts", row_id))
            self.assertEqual(len(check.scan("accounts")), 2)

        tx = db.begin()
        tx.commit()
        with self.assertRaises(TransactionAbortedError):
            tx.get("accounts", self.alice)
        with self.assertRaises(TransactionError):
            tx.commit()

    def test_serializable_rejects_write_skew_while_repeatable_read_allows_it(self):
        def run_skew(level, name):
            db = Database(self.root / name, default_isolation=level)
            try:
                db.create_table("doctors", ["name", "on_call"])
                with db.transaction() as tx:
                    first = tx.insert("doctors", ("Alice", True))
                    second = tx.insert("doctors", ("Bob", True))

                barrier = threading.Barrier(2)
                outcome = {}

                def worker(tx_name, row_id):
                    try:
                        with db.transaction() as tx:
                            tx.scan("doctors")
                            barrier.wait(timeout=5)
                            tx.update("doctors", row_id, {"on_call": False})
                        outcome[tx_name] = "committed"
                    except SerializationFailure:
                        outcome[tx_name] = "serialization-failure"
                    except Exception as exc:  # pragma: no cover - diagnostic
                        outcome[tx_name] = f"unexpected:{type(exc).__name__}"

                threads = [
                    threading.Thread(target=worker, args=("t1", first)),
                    threading.Thread(target=worker, args=("t2", second)),
                ]
                for thread in threads:
                    thread.start()
                for thread in threads:
                    thread.join(timeout=10)
                    self.assertFalse(thread.is_alive(), "worker thread hung")
                with db.transaction() as tx:
                    final = tx.scan("doctors")
                return outcome, {row_id: values for row_id, values in final}
            finally:
                db.close()

        rr_outcome, rr_final = run_skew("REPEATABLE READ", "rr")
        self.assertEqual(set(rr_outcome.values()), {"committed"})
        self.assertEqual(sorted(v[1] for v in rr_final.values()), [False, False])

        ser_outcome, ser_final = run_skew("SERIALIZABLE", "ser")
        self.assertEqual(sorted(ser_outcome.values()),
                         ["committed", "serialization-failure"])
        # At least one doctor remains on call: the unsafe write skew was stopped.
        self.assertEqual(sorted(v[1] for v in ser_final.values()), [False, True])

    def test_serializable_prevents_phantom_from_concurrent_insert(self):
        db = Database(self.root / "phantom")
        self.addCleanup(db.close)
        db.create_table("events", ["id", "kind"])
        tx = db.begin("SERIALIZABLE")
        try:
            self.assertEqual(tx.scan("events"), [])
            with db.transaction("READ COMMITTED") as writer:
                writer.insert("events", (1, "external"))
            # Snapshot protects the scanner from seeing the phantom...
            self.assertEqual(tx.scan("events"), [])
            # ...but validation at commit notices the concurrent write to the
            # table this transaction scanned.
            self.assertTrue(tx.insert("events", (2, "local")))
            with self.assertRaises(SerializationFailure):
                tx.commit()
        finally:
            if tx.state == "ACTIVE":
                tx.rollback()
        self.assertEqual(tx.state, "ABORTED")
        with db.transaction() as check:
            self.assertEqual(check.scan("events"), [(0, (1, "external"))])

    def test_select_projection_predicate_and_validation(self):
        db = Database(self.root / "select")
        self.addCleanup(db.close)
        db.create_table("students", ["id", "name", "gpa"])
        with db.transaction() as tx:
            tx.insert("students", (1, "A", 2.0))
            tx.insert("students", (2, "B", 3.5))
            tx.insert("students", (3, "C", 1.0))

        with db.transaction() as tx:
            rows = tx.select(
                "students",
                columns=["name", "gpa"],
                predicate=lambda row: row[2] >= 2.0,
            )
            self.assertEqual(rows, [("A", 2.0), ("B", 3.5)])
            with self.assertRaises(ValueError):
                tx.select("students", columns=["missing"])
            with self.assertRaises(TypeError):
                tx.scan("students", predicate=123)

        with self.assertRaises(KeyError):
            with db.transaction() as tx:
                tx.get("missing_table", 0)

    def test_isolation_level_parsing(self):
        self.assertIs(IsolationLevel.parse("rc"), IsolationLevel.READ_COMMITTED)
        self.assertIs(IsolationLevel.parse("REPEATABLE-READ"), IsolationLevel.REPEATABLE_READ)
        self.assertIs(IsolationLevel.parse("serializable"), IsolationLevel.SERIALIZABLE)
        with self.assertRaises(ValueError):
            IsolationLevel.parse("chaotic")


if __name__ == "__main__":
    unittest.main()
