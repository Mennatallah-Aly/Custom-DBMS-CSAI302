"""WAL rules, ARIES redo/undo, checkpoints and crash-recovery tests for M4."""

import json
import tempfile
import unittest
import zlib
from pathlib import Path

from transactions import Database
from transactions.errors import SimulatedCrash
from transactions.page import RowPage
from transactions.storage import WALDisk, decode_chain


def _disk_chain(db_root: Path, table: str, page_id: int = 0) -> list:
    raw = (db_root / "tables" / f"{table}.db").read_bytes()
    offset = page_id * RowPage.PAGE_SIZE
    page = RowPage.from_bytes(raw[offset:offset + RowPage.PAGE_SIZE], expected_page_id=page_id)
    return decode_chain(page.payload)


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self._temp = tempfile.TemporaryDirectory(prefix="m4-recovery-")
        self.addCleanup(self._temp.cleanup)
        self.root = Path(self._temp.name)

    def _base(self, name="db", value=10):
        db = Database(self.root / name, default_isolation="READ COMMITTED")
        self.addCleanup(self._safe_close, db)
        db.create_table("accounts", ["id", "balance"])
        with db.transaction() as tx:
            row_id = tx.insert("accounts", (1, value))
        return db, row_id

    @staticmethod
    def _safe_close(db):
        try:
            db.close()
        except Exception:
            pass

    def test_clean_reopen_persists_committed_work(self):
        db, row_id = self._base()
        with db.transaction() as tx:
            tx.update("accounts", row_id, {"balance": 20})
        other = db
        with other.transaction() as tx:
            tx.insert("accounts", (2, 5))
            extra = tx.scan("accounts")[-1][0]
            tx.update("accounts", extra, {"balance": 6})
        with db.transaction() as tx:
            tx.delete("accounts", extra)
        db.close()

        reopened = Database(self.root / "db")
        self.addCleanup(reopened.close)
        stats = reopened.recovery_stats
        self.assertEqual(stats["losers"], [])
        with reopened.transaction() as tx:
            self.assertEqual(tx.scan("accounts"), [(row_id, (1, 20))])

    def test_redo_winner_when_commit_durable_but_page_lost(self):
        db, row_id = self._base(name="redo", value=10)
        db.flush_pages()
        with db.transaction() as tx:
            tx.update("accounts", row_id, {"balance": 500})
        txid = None
        # The data page was never flushed: disk still has the old version
        # chain even though COMMIT was forced to the WAL.
        disk_chain_before = _disk_chain(self.root / "redo", "accounts", row_id)
        self.assertNotIn(500, [version[2][1] for version in disk_chain_before])

        db.simulate_crash()
        reopened = Database(self.root / "redo")
        self.addCleanup(reopened.close)
        stats = reopened.recovery_stats
        self.assertGreaterEqual(stats["phases"]["redo"]["applied"], 1)
        self.assertEqual(stats["losers"], [])
        with reopened.transaction() as tx:
            self.assertEqual(tx.get("accounts", row_id), (1, 500))

    def test_undo_loser_with_steal_and_multiple_updates(self):
        db, row_id = self._base(name="undo", value=100)
        db.flush_pages()

        loser = db.begin("READ COMMITTED")
        txid = loser.txid
        self.assertTrue(loser.update("accounts", row_id, {"balance": 200}))
        self.assertTrue(loser.update("accounts", row_id, {"balance": 300}))
        # Steal: the uncommitted dirty page reaches disk before abort/crash.
        db.flush_pages()
        stolen_chain = _disk_chain(self.root / "undo", "accounts", row_id)
        self.assertEqual(stolen_chain[-1][2][1], 300)

        db.simulate_crash()
        reopened = Database(self.root / "undo")
        self.addCleanup(reopened.close)
        stats = reopened.recovery_stats
        self.assertIn(txid, stats["losers"])
        self.assertEqual(stats["phases"]["undo"]["clrs_written"], 2)
        self.assertEqual(stats["phases"]["undo"]["losers_undone"], 1)
        with reopened.transaction() as tx:
            self.assertEqual(tx.get("accounts", row_id), (1, 100))

    def test_checkpoint_recovery_with_committed_winner_and_active_loser(self):
        db, row_id = self._base(name="ckpt", value=10)
        with db.transaction() as tx:
            tx.update("accounts", row_id, {"balance": 20})

        loser = db.begin("READ COMMITTED")
        txid = loser.txid
        self.assertTrue(loser.update("accounts", row_id, {"balance": 999}))
        checkpoint_lsn = db.checkpoint()
        self.assertGreater(checkpoint_lsn, 0)
        # Checkpoint flushed the loser's dirty page too; only the WAL and the
        # checkpoint's active-transaction table can undo it after a crash.
        self.assertEqual(_disk_chain(self.root / "ckpt", "accounts", row_id)[-1][2][1], 999)

        db.simulate_crash()
        reopened = Database(self.root / "ckpt")
        self.addCleanup(reopened.close)
        stats = reopened.recovery_stats
        self.assertTrue(stats["checkpoint_used"])
        self.assertEqual(stats["checkpoint_lsn"], checkpoint_lsn)
        self.assertIn(txid, stats["losers"])
        with reopened.transaction() as tx:
            self.assertEqual(tx.get("accounts", row_id), (1, 20))

    def test_recovery_can_crash_after_first_clr_and_resume(self):
        db, row_id = self._base(name="during", value=10)
        db.flush_pages()
        loser = db.begin("READ COMMITTED")
        txid = loser.txid
        loser.update("accounts", row_id, {"balance": 20})
        loser.update("accounts", row_id, {"balance": 30})
        db.flush_pages()
        db.simulate_crash()

        events = []

        def fault(event, info):
            events.append(event)
            if event == "undo_clr":
                raise SimulatedCrash("injected crash during recovery undo")

        with self.assertRaises(SimulatedCrash):
            Database(self.root / "during", recovery_fault=fault)
        self.assertIn("redo", events)
        self.assertEqual(events.count("undo_clr"), 1)

        resumed = Database(self.root / "during")
        self.addCleanup(resumed.close)
        stats = resumed.recovery_stats
        self.assertIn(txid, stats["losers"])
        # Redo re-applies the CLR that reached the WAL before the injected
        # crash; undo finishes the older update.
        self.assertGreaterEqual(stats["phases"]["redo"]["applied"], 1)
        self.assertEqual(stats["phases"]["undo"]["clrs_written"], 1)
        with resumed.transaction() as tx:
            self.assertEqual(tx.get("accounts", row_id), (1, 10))

    def test_torn_wal_tail_is_discarded_on_open(self):
        db, row_id = self._base(name="torn", value=10)
        with db.transaction() as tx:
            tx.update("accounts", row_id, {"balance": 20})
        db.close()

        wal_path = self.root / "torn" / "wal.log"
        good_size = wal_path.stat().st_size
        wal_path.write_bytes(wal_path.read_bytes() + b'{"crc":123,"record":{"lsn":999')
        reopened = Database(self.root / "torn")
        self.addCleanup(reopened.close)
        self.assertLess(wal_path.stat().st_size, good_size + 40)
        # The intact prefix is recovered and the database accepts new work.
        with reopened.transaction() as tx:
            self.assertEqual(tx.get("accounts", row_id), (1, 20))
            tx.update("accounts", row_id, {"balance": 30})
        reopened.close()
        final = Database(self.root / "torn")
        self.addCleanup(final.close)
        with final.transaction() as tx:
            self.assertEqual(tx.get("accounts", row_id), (1, 30))

    def test_wal_contains_checksummed_aries_record_types(self):
        db = Database(self.root / "types", default_isolation="READ COMMITTED")
        db.create_table("items", ["id", "value"])
        with db.transaction() as tx:
            row_id = tx.insert("items", (1, "a"))
        tx = db.begin("READ COMMITTED")
        tx.update("items", row_id, {"value": "b"})
        tx.rollback()
        db.checkpoint()
        db.close()

        lines = (self.root / "types" / "wal.log").read_text(encoding="utf-8").splitlines()
        kinds = set()
        for line in lines:
            envelope = json.loads(line)
            payload = envelope["record"]
            expected = zlib.crc32(
                json.dumps(payload, sort_keys=True, separators=(",", ":"),
                           ensure_ascii=False).encode("utf-8")
            ) & 0xFFFFFFFF
            self.assertEqual(envelope["crc"], expected)
            kinds.add(payload["type"])
        self.assertTrue(
            {"BEGIN", "UPDATE", "COMMIT", "ABORT", "CLR", "END", "CHECKPOINT"} <= kinds,
            kinds,
        )

        reopened = Database(self.root / "types")
        self.addCleanup(reopened.close)
        self.assertTrue(reopened.recovery_stats["checkpoint_used"])
        with reopened.transaction() as tx:
            self.assertEqual(tx.get("items", row_id), (1, "a"))

    def test_wal_disk_forces_log_before_writing_data_page(self):
        events = []

        class FakeWal:
            def flush(self, force=True):
                events.append(("wal.flush", force))

        class FakeDisk:
            def write_page(self, page_id, data):
                events.append(("disk.write_page", page_id, data))

        WALDisk(FakeDisk(), FakeWal()).write_page(7, b"image")
        self.assertEqual(events, [("wal.flush", True), ("disk.write_page", 7, b"image")])

    def test_clean_close_rolls_back_active_transactions(self):
        db, row_id = self._base(name="close", value=10)
        tx = db.begin("READ COMMITTED")
        tx.update("accounts", row_id, {"balance": 777})
        self.assertEqual(tx.state, "ACTIVE")
        db.close()
        self.assertEqual(tx.state, "ABORTED")

        reopened = Database(self.root / "close")
        self.addCleanup(reopened.close)
        self.assertEqual(reopened.recovery_stats["losers"], [])
        with reopened.transaction() as tx:
            self.assertEqual(tx.get("accounts", row_id), (1, 10))


if __name__ == "__main__":
    unittest.main()
