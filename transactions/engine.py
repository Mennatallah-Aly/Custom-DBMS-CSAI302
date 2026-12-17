"""MVCC transaction engine with WAL/ARIES recovery and strict 2PL locking.

Public entry points
-------------------
``Database(path, ...)``
    Opens (or creates) a directory containing ``catalog.json``, ``wal.log`` and
    ``tables/*.db``.  Opening an existing database runs ARIES recovery before
    any transaction is allowed.
``db.create_table(name, columns)``
    Administrative DDL (not part of a user transaction).
``db.transaction(isolation=...)`` / ``db.begin(...)``
    Starts a transaction.  The context manager commits on normal exit and
    rolls back on exceptions, including deadlock/serialization failures.
``Transaction``
    ``insert``, ``get``, ``scan``, ``select``, ``update``, ``delete``,
    ``commit``, ``rollback``.

Isolation summary
-----------------
READ UNCOMMITTED  statement snapshot; sees active transactions' versions
READ COMMITTED    fresh statement snapshot; no dirty reads
REPEATABLE READ   fixed transaction snapshot + first-committer-wins
SERIALIZABLE      fixed snapshot + commit-time read-set/predicate validation
"""

import json
import math
import os
import re
import tempfile
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from .errors import (
    DeadlockError,
    LockTimeoutError,
    RecoveryError,
    SerializationFailure,
    TransactionAbortedError,
    TransactionError,
)
from .isolation import IsolationLevel
from .lock_manager import LockManager
from .storage import TableStorage, encode_chain
from .wal import WriteAheadLog

_TABLE_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_ACTIVE = "ACTIVE"
_COMMITTING = "COMMITTING"
_ABORTING = "ABORTING"
_COMMITTED = "COMMITTED"
_ABORTED = "ABORTED"


@dataclass(frozen=True)
class CommitEntry:
    commit_ts: int
    txid: int
    write_rows: frozenset
    write_tables: frozenset


def _validate_row(values, columns: tuple[str, ...]) -> list:
    if isinstance(values, (str, bytes, bytearray)) or not isinstance(values, Sequence):
        raise TypeError("A row must be a sequence of field values")
    if len(values) != len(columns):
        raise ValueError("Row width differs from the table schema")
    clean = []
    for value in values:
        if value is not None and type(value) not in (int, float, bool, str):
            raise TypeError("Fields must be integers, floats, booleans, strings or None")
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("Float fields must be finite")
        clean.append(value)
    return clean


class Transaction:
    def __init__(self, db: "Database", txid: int, isolation: IsolationLevel, snapshot_ts: int):
        self.db = db
        self.txid = txid
        self.isolation = isolation
        self.snapshot_ts = snapshot_ts
        self.state = _ACTIVE
        self.last_lsn = 0
        self.read_rows: set[tuple[str, int]] = set()
        self.scanned_tables: set[str] = set()
        self.write_rows: set[tuple[str, int]] = set()
        self.write_tables: set[str] = set()

    def _check_active(self) -> None:
        if self.state != _ACTIVE:
            raise TransactionAbortedError(
                f"Transaction {self.txid} is {self.state.lower()} and cannot run statements"
            )

    def __repr__(self) -> str:
        return (f"Transaction(txid={self.txid}, isolation={self.isolation.value}, "
                f"state={self.state})")

    # -- reads -------------------------------------------------------------
    def get(self, table: str, row_id: int) -> tuple | None:
        with self.db._latch:
            self._check_active()
            if type(row_id) is not int:
                raise TypeError("row_id must be an integer")
            storage = self.db._get_table(table)
            if self.isolation.validates_read_set:
                self.read_rows.add((table, row_id))
            chain = storage.read_chain(row_id)
            snapshot = self.db._snapshot_for(self)
            idx = self.db._visible_index(chain, self, snapshot)
            if idx is None:
                return None
            return tuple(chain[idx][2])

    def scan(self, table: str, predicate=None) -> list[tuple[int, tuple]]:
        """Return visible ``(row_id, values)`` pairs; optionally filter values."""
        if predicate is not None and not callable(predicate):
            raise TypeError("predicate must be callable or None")
        with self.db._latch:
            self._check_active()
            storage = self.db._get_table(table)
            snapshot = self.db._snapshot_for(self)
            if self.isolation.validates_read_set:
                self.scanned_tables.add(table)
            out: list[tuple[int, tuple]] = []
            for page_id in range(storage.page_count()):
                chain = storage.read_chain(page_id)
                idx = self.db._visible_index(chain, self, snapshot)
                if idx is None:
                    continue
                values = tuple(chain[idx][2])
                if predicate is not None and not predicate(values):
                    continue
                out.append((page_id, values))
            return out

    def select(self, table: str, columns: Sequence[str] | None = None,
               predicate=None) -> list[tuple]:
        """Convenience projection over ``scan``."""
        storage = self.db._get_table(table)
        if columns is None:
            return [values for _, values in self.scan(table, predicate)]
        if isinstance(columns, str) or not isinstance(columns, Sequence) or not columns:
            raise ValueError("columns must be a non-empty sequence of names")
        indices = []
        for column in columns:
            if column not in storage.columns:
                raise ValueError(f"Unknown column: {column}")
            indices.append(storage.columns.index(column))
        rows = self.scan(table, predicate)
        return [tuple(values[i] for i in indices) for _, values in rows]

    # -- writes ------------------------------------------------------------
    def insert(self, table: str, values: Sequence) -> int:
        with self.db._latch:
            self._check_active()
            storage = self.db._get_table(table)
            row = _validate_row(values, storage.columns)
            chain = [[self.txid, 0, row]]
            payload = encode_chain(chain)
            row_id = storage.page_count()
            storage.modify_page(row_id, payload, self.db._log_callback(self))
            self.write_rows.add((table, row_id))
            self.write_tables.add(table)
            return row_id

    def _lock_row(self, table: str, row_id: int) -> None:
        try:
            self.db.lock_manager.acquire(
                self.txid, ("row", table, row_id), "X",
                timeout=self.db.lock_timeout,
            )
        except (DeadlockError, LockTimeoutError):
            # Free locks and undo partial work so a victim does not stay stuck
            # waiting for the caller to notice.
            self.db._rollback_tx(self)
            raise

    def update(self, table: str, row_id: int, new_values) -> bool:
        self._check_active()
        if type(row_id) is not int:
            raise TypeError("row_id must be an integer")
        self.db._get_table(table)  # fail before taking a lock
        self._lock_row(table, row_id)
        try:
            with self.db._latch:
                self._check_active()
                storage = self.db._get_table(table)
                snapshot = self.db._snapshot_for(self)
                chain = storage.read_chain(row_id)
                if not chain:
                    return False
                idx = self.db._visible_index(chain, self, snapshot)
                if idx is None:
                    if self.isolation.uses_fixed_snapshot and self.db._has_write_conflict(chain, self):
                        raise SerializationFailure(
                            "Row changed after this transaction's snapshot"
                        )
                    return False
                if self.isolation.uses_fixed_snapshot and self.db._has_write_conflict(chain, self):
                    raise SerializationFailure(
                        "Concurrent transaction modified the row after this snapshot"
                    )

                visible = list(chain[idx][2])
                computed = self._compute_new_values(new_values, visible, storage.columns)
                new_chain = [list(version) for version in chain]
                new_chain[idx][1] = self.txid
                new_chain.append([self.txid, 0, computed])
                payload = encode_chain(new_chain)
                storage.modify_page(row_id, payload, self.db._log_callback(self))
                if self.isolation.validates_read_set:
                    self.read_rows.add((table, row_id))
                self.write_rows.add((table, row_id))
                self.write_tables.add(table)
                return True
        except SerializationFailure:
            self.db._rollback_tx(self)
            raise

    def delete(self, table: str, row_id: int) -> bool:
        self._check_active()
        if type(row_id) is not int:
            raise TypeError("row_id must be an integer")
        self.db._get_table(table)
        self._lock_row(table, row_id)
        try:
            with self.db._latch:
                self._check_active()
                storage = self.db._get_table(table)
                snapshot = self.db._snapshot_for(self)
                chain = storage.read_chain(row_id)
                if not chain:
                    return False
                idx = self.db._visible_index(chain, self, snapshot)
                if idx is None:
                    if self.isolation.uses_fixed_snapshot and self.db._has_write_conflict(chain, self):
                        raise SerializationFailure(
                            "Row changed after this transaction's snapshot"
                        )
                    return False
                if self.isolation.uses_fixed_snapshot and self.db._has_write_conflict(chain, self):
                    raise SerializationFailure(
                        "Concurrent transaction modified the row after this snapshot"
                    )
                new_chain = [list(version) for version in chain]
                new_chain[idx][1] = self.txid
                payload = encode_chain(new_chain)
                storage.modify_page(row_id, payload, self.db._log_callback(self))
                if self.isolation.validates_read_set:
                    self.read_rows.add((table, row_id))
                self.write_rows.add((table, row_id))
                self.write_tables.add(table)
                return True
        except SerializationFailure:
            self.db._rollback_tx(self)
            raise

    @staticmethod
    def _compute_new_values(new_values, visible: list, columns: tuple[str, ...]) -> list:
        if callable(new_values):
            result = new_values(tuple(visible))
            return _validate_row(result, columns)
        if isinstance(new_values, Mapping):
            row = list(visible)
            for column, value in new_values.items():
                if column not in columns:
                    raise ValueError(f"Unknown column: {column}")
                row[columns.index(column)] = value
            return _validate_row(row, columns)
        return _validate_row(new_values, columns)

    # -- ending the transaction -------------------------------------------
    def commit(self) -> int:
        return self.db._commit_tx(self)

    def rollback(self) -> None:
        if self.state == _ABORTED:
            return
        if self.state != _ACTIVE:
            raise TransactionError(f"Cannot roll back a transaction that is {self.state}")
        self.db._rollback_tx(self)


class Database:
    def __init__(
        self,
        path: str | Path,
        *,
        default_isolation: IsolationLevel | str | None = IsolationLevel.SERIALIZABLE,
        pool_size: int = 64,
        policy: str = "LRU",
        lock_timeout: float | None = 10.0,
        recovery_fault=None,
    ) -> None:
        if pool_size <= 0:
            raise ValueError("pool_size must be positive")
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.default_isolation = IsolationLevel.parse(default_isolation)
        self.pool_size = pool_size
        self.policy = policy
        self.lock_timeout = lock_timeout
        self.lock_manager = LockManager()
        self._latch = threading.RLock()
        self._closed = False
        self._crashed = False

        self._catalog_path = self.path / "catalog.json"
        self._catalog: dict[str, dict] = self._load_catalog()
        self._wal = WriteAheadLog(self.path / "wal.log")
        self.tables: dict[str, TableStorage] = {}
        self._active_txs: dict[int, Transaction] = {}
        self._tx_status: dict[int, str] = {}
        self._commit_ts: dict[int, int] = {}
        self._commit_history: list[CommitEntry] = []
        self._next_txid = 1
        self._commit_counter = 0
        self.recovery_stats: dict = {}

        try:
            tables_dir = self.path / "tables"
            tables_dir.mkdir(exist_ok=True)
            for name, meta in self._catalog.items():
                columns = tuple(meta["columns"])
                self.tables[name] = TableStorage(
                    tables_dir / f"{name}.db", name, columns, self._wal,
                    pool_size=pool_size, policy=policy,
                )
            self._recover(recovery_fault)
        except BaseException:
            self._close_after_failed_startup()
            raise

    # -- catalog / lifecycle ----------------------------------------------
    def _load_catalog(self) -> dict:
        if not self._catalog_path.exists():
            return {}
        try:
            data = json.loads(self._catalog_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RecoveryError("Cannot read database catalog") from exc
        if not isinstance(data, dict) or not isinstance(data.get("tables", {}), dict):
            raise RecoveryError("Malformed database catalog")
        return data.get("tables", {})

    def _save_catalog(self) -> None:
        payload = json.dumps({"tables": self._catalog}, indent=2, sort_keys=True)
        fd, temp_name = tempfile.mkstemp(dir=self.path, prefix=".catalog-", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_name, self._catalog_path)
        finally:
            if os.path.exists(temp_name):
                os.unlink(temp_name)

    def create_table(self, name: str, columns: Sequence[str]) -> None:
        with self._latch:
            if self._closed:
                raise TransactionError("Database is closed")
            if not isinstance(name, str) or not _TABLE_NAME.match(name):
                raise ValueError("Table name must match ^[A-Za-z_][A-Za-z0-9_]*$")
            if name in self._catalog:
                raise ValueError(f"Table already exists: {name}")
            if isinstance(columns, str) or not isinstance(columns, Sequence) or not columns:
                raise ValueError("Supply a non-empty sequence of column names")
            cols = tuple(columns)
            if any(not isinstance(c, str) or not c for c in cols) or len(set(cols)) != len(cols):
                raise ValueError("Column names must be unique non-empty strings")
            # Create the table file first; a crash before the catalog rename
            # leaves only an orphan file that is ignored on reopen.
            tables_dir = self.path / "tables"
            tables_dir.mkdir(exist_ok=True)
            path = tables_dir / f"{name}.db"
            if not path.exists():
                path.touch()
            self._catalog[name] = {"columns": list(cols)}
            self._save_catalog()
            self.tables[name] = TableStorage(
                path, name, cols, self._wal,
                pool_size=self.pool_size, policy=self.policy,
            )

    def list_tables(self) -> list[str]:
        return sorted(self.tables)

    def table_columns(self, name: str) -> tuple[str, ...]:
        return self._get_table(name).columns

    def _get_table(self, name: str) -> TableStorage:
        if not isinstance(name, str):
            raise TypeError("Table name must be a string")
        try:
            return self.tables[name]
        except KeyError:
            raise KeyError(f"Unknown table: {name}") from None

    def close(self) -> None:
        with self._latch:
            if self._closed:
                return
            for tx in list(self._active_txs.values()):
                if tx.state == _ACTIVE:
                    self._rollback_tx(tx)
            self._wal.flush(force=True)
            for storage in self.tables.values():
                storage.flush()
            self._wal.flush(force=True)
            for storage in self.tables.values():
                storage.close(flush=False)
            self._wal.close(force=True)
            self._closed = True

    def __enter__(self) -> "Database":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def simulate_crash(self) -> None:
        """Abandon in-memory buffers and active transactions without cleaning up.

        Used by crash-recovery tests and benchmarks to emulate a process crash:
        committed WAL records and any already-evicted data pages survive, dirty
        buffer frames do not, and losers are left for recovery to undo.
        """
        with self._latch:
            if self._closed:
                return
            for storage in self.tables.values():
                storage.close(flush=False)  # drops dirty buffer frames
            self._wal.close(force=False)
            self._closed = True
            self._crashed = True

    def _close_after_failed_startup(self) -> None:
        for storage in getattr(self, "tables", {}).values():
            try:
                storage.close(flush=False)
            except Exception:
                pass
        try:
            self._wal.close(force=False)
        except Exception:
            pass
        self._closed = True

    def flush_pages(self) -> None:
        """Force WAL then write every dirty buffer frame (steal/no-force helper)."""
        with self._latch:
            self._wal.flush(force=True)
            for storage in self.tables.values():
                storage.flush()
            self._wal.flush(force=True)

    # -- transactions ------------------------------------------------------
    def begin(self, isolation: IsolationLevel | str | None = None) -> Transaction:
        level = self.default_isolation if isolation is None else IsolationLevel.parse(isolation)
        with self._latch:
            if self._closed:
                raise TransactionError("Database is closed")
            txid = self._next_txid
            self._next_txid += 1
            snapshot = self._commit_counter
            tx = Transaction(self, txid, level, snapshot)
            self._tx_status[txid] = _ACTIVE
            self._active_txs[txid] = tx
            rec = self._wal.append(type="BEGIN", txid=txid, prev_lsn=0)
            tx.last_lsn = rec.lsn
            return tx

    def transaction(self, isolation: IsolationLevel | str | None = None):
        db = self

        class _Context:
            def __enter__(self):
                self.tx = db.begin(isolation)
                return self.tx

            def __exit__(self, exc_type, exc, tb):
                if exc_type is None:
                    if self.tx.state == _ACTIVE:
                        self.tx.commit()
                else:
                    if self.tx.state == _ACTIVE:
                        self.tx.rollback()
                return False

        return _Context()

    def _snapshot_for(self, tx: Transaction) -> int:
        if tx.isolation.uses_fixed_snapshot:
            return tx.snapshot_ts
        return self._commit_counter

    @staticmethod
    def _creator_visible(txid: int, tx: Transaction, snapshot: int,
                         isolation: IsolationLevel, status: dict, commit_ts: dict) -> bool:
        if txid == tx.txid:
            return True
        state = status.get(txid)
        if state == _COMMITTED:
            return commit_ts.get(txid, 0) <= snapshot
        if state == _ACTIVE:
            return isolation.sees_uncommitted
        return False

    @staticmethod
    def _deletion_visible(xmax: int, tx: Transaction, snapshot: int,
                          isolation: IsolationLevel, status: dict, commit_ts: dict) -> bool:
        if not xmax:
            return False
        if xmax == tx.txid:
            return True
        state = status.get(xmax)
        if state == _COMMITTED:
            return commit_ts.get(xmax, 0) <= snapshot
        if state == _ACTIVE:
            return isolation.sees_uncommitted
        return False

    def _visible_index(self, chain: list | None, tx: Transaction, snapshot: int) -> int | None:
        if not chain:
            return None
        isolation = tx.isolation
        for i in range(len(chain) - 1, -1, -1):
            version = chain[i]
            if not isinstance(version, list) or len(version) < 3:
                raise RecoveryError("Malformed row version")
            xmin, xmax = int(version[0]), int(version[1])
            if (self._creator_visible(xmin, tx, snapshot, isolation,
                                       self._tx_status, self._commit_ts)
                    and not self._deletion_visible(xmax, tx, snapshot, isolation,
                                                   self._tx_status, self._commit_ts)):
                return i
        return None

    def _has_write_conflict(self, chain: list, tx: Transaction) -> bool:
        """First-committer-wins check for REPEATABLE READ and SERIALIZABLE."""
        for version in chain:
            xmin, xmax = int(version[0]), int(version[1])
            if (xmin != tx.txid and self._tx_status.get(xmin) == _COMMITTED
                    and self._commit_ts.get(xmin, 0) > tx.snapshot_ts):
                return True
            if (xmax not in (0, tx.txid) and self._tx_status.get(xmax) == _COMMITTED
                    and self._commit_ts.get(xmax, 0) > tx.snapshot_ts):
                return True
        return False

    # -- logging / commit / abort -----------------------------------------
    def _log_callback(self, tx: Transaction):
        def log(table: str, page_id: int, before: bytes, after: bytes) -> int:
            rec = self._wal.append(
                type="UPDATE", txid=tx.txid, prev_lsn=tx.last_lsn,
                table=table, page_id=page_id, before=before, after=after,
            )
            tx.last_lsn = rec.lsn
            return rec.lsn
        return log

    def _prune_commit_history(self) -> None:
        snapshots = [
            tx.snapshot_ts for tx in self._active_txs.values()
            if tx.isolation.validates_read_set and tx.state == _ACTIVE
        ]
        if not snapshots:
            self._commit_history.clear()
            return
        horizon = min(snapshots)
        self._commit_history = [e for e in self._commit_history if e.commit_ts > horizon]

    def _commit_tx(self, tx: Transaction) -> int:
        with self._latch:
            if tx.state != _ACTIVE:
                raise TransactionError(f"Transaction {tx.txid} is {tx.state} and cannot commit")

            if tx.isolation.validates_read_set:
                for entry in self._commit_history:
                    if entry.commit_ts <= tx.snapshot_ts:
                        continue
                    if (entry.write_tables & tx.scanned_tables) or (
                        entry.write_rows & tx.read_rows
                    ):
                        self._rollback_tx(tx)
                        raise SerializationFailure(
                            "Serializable validation failed: a concurrent transaction "
                            "committed a write that this transaction read"
                        )

            self._commit_counter += 1
            commit_ts = self._commit_counter
            rec = self._wal.append(
                type="COMMIT", txid=tx.txid, prev_lsn=tx.last_lsn, commit_ts=commit_ts,
            )
            tx.last_lsn = rec.lsn
            # Durability point: commit returns only after the COMMIT record (and
            # therefore all preceding log records) reach stable storage.
            self._wal.flush(force=True)
            tx.state = _COMMITTED
            self._tx_status[tx.txid] = _COMMITTED
            self._commit_ts[tx.txid] = commit_ts
            self._active_txs.pop(tx.txid, None)
            if tx.write_rows or tx.write_tables:
                self._commit_history.append(CommitEntry(
                    commit_ts, tx.txid,
                    frozenset(tx.write_rows), frozenset(tx.write_tables),
                ))
            self.lock_manager.release_all(tx.txid)
            self._prune_commit_history()
            return commit_ts

    def _rollback_tx(self, tx: Transaction) -> None:
        with self._latch:
            if tx.state == _ABORTED:
                return
            if tx.state == _COMMITTED:
                raise TransactionError("Cannot roll back a committed transaction")
            tx.state = _ABORTING
            abort_rec = self._wal.append(
                type="ABORT", txid=tx.txid, prev_lsn=tx.last_lsn,
            )
            tx.last_lsn = abort_rec.lsn
            next_lsn = abort_rec.prev_lsn
            while next_lsn:
                rec = self._wal.get(next_lsn)
                if rec.txid != tx.txid:
                    raise RecoveryError(
                        f"Transaction {tx.txid} has a broken prevLSN chain at LSN {next_lsn}"
                    )
                if rec.type == "CLR":
                    next_lsn = rec.undo_next_lsn
                    continue
                if rec.type == "ABORT":
                    next_lsn = rec.prev_lsn
                    continue
                if rec.type == "UPDATE":
                    clr = self._wal.append(
                        type="CLR", txid=tx.txid, prev_lsn=tx.last_lsn,
                        table=rec.table, page_id=rec.page_id,
                        after=rec.before, undo_next_lsn=rec.prev_lsn,
                    )
                    tx.last_lsn = clr.lsn
                    self.tables[rec.table].apply_image(rec.page_id, clr.after, clr.lsn)
                    next_lsn = rec.prev_lsn
                    continue
                if rec.type == "BEGIN":
                    break
                if rec.type == "COMMIT":
                    raise RecoveryError("Found COMMIT while undoing an uncommitted transaction")
                next_lsn = rec.prev_lsn
            end_rec = self._wal.append(
                type="END", txid=tx.txid, prev_lsn=tx.last_lsn,
            )
            tx.last_lsn = end_rec.lsn
            self._wal.flush(force=True)
            tx.state = _ABORTED
            self._tx_status[tx.txid] = _ABORTED
            self._active_txs.pop(tx.txid, None)
            self.lock_manager.release_all(tx.txid)
            self._prune_commit_history()

    def checkpoint(self) -> int:
        """Quiescent-ish checkpoint: flush pages, then record active transactions.

        The engine latch is held, so no statement can change a page while the
        checkpoint flushes dirty frames and writes its record.  Dirty pages are
        written *before* the CHECKPOINT record, so recovery using that record can
        assume every page before the checkpoint is already on disk.
        """
        with self._latch:
            if self._closed:
                raise TransactionError("Database is closed")
            self._wal.flush(force=True)
            for storage in self.tables.values():
                storage.flush()
            active = {
                tx.txid: tx.last_lsn for tx in self._active_txs.values()
                if tx.state == _ACTIVE
            }
            rec = self._wal.append(
                type="CHECKPOINT", txid=0, prev_lsn=0, active_txs=active,
            )
            self._wal.flush(force=True)
            return rec.lsn

    # -- ARIES recovery ----------------------------------------------------
    def _recover(self, fault=None) -> None:
        started = time.perf_counter()
        records = list(self._wal.records)
        if not records:
            self._tx_status = {}
            self._commit_ts = {}
            self._next_txid = 1
            self._commit_counter = 0
            self._commit_history = []
            self.recovery_stats = {
                "phases": {"analysis": {}, "redo": {}, "undo": {}},
                "duration_ms": (time.perf_counter() - started) * 1000.0,
                "checkpoint_used": False,
                "losers": [],
                "winners": [],
            }
            return

        def notify(event: str, info: dict) -> None:
            if fault is not None:
                fault(event, info)

        last_checkpoint_index = -1
        for index, record in enumerate(records):
            if record.type == "CHECKPOINT":
                last_checkpoint_index = index

        # ---- Analysis ----------------------------------------------------
        tx_table: dict[int, dict] = {}
        dirty_pages: dict[tuple[str, int], int] = {}
        if last_checkpoint_index >= 0:
            checkpoint = records[last_checkpoint_index]
            for txid, last_lsn in checkpoint.active_txs.items():
                tx_table[int(txid)] = {"status": "RUNNING", "last_lsn": int(last_lsn)}
            scan_start = last_checkpoint_index + 1
        else:
            scan_start = 0

        analyzed = 0
        for record in records[scan_start:]:
            analyzed += 1
            kind = record.type
            if kind == "BEGIN":
                entry = tx_table.setdefault(record.txid, {"status": "RUNNING", "last_lsn": 0})
                entry["last_lsn"] = record.lsn
                entry.setdefault("status", "RUNNING")
            elif kind == "UPDATE":
                entry = tx_table.setdefault(record.txid, {"status": "RUNNING", "last_lsn": 0})
                entry["last_lsn"] = record.lsn
                entry.setdefault("status", "RUNNING")
                dirty_pages.setdefault((record.table, record.page_id), record.lsn)
            elif kind == "CLR":
                entry = tx_table.setdefault(record.txid, {"status": "RUNNING", "last_lsn": 0})
                entry["last_lsn"] = record.lsn
                entry.setdefault("status", "RUNNING")
                dirty_pages.setdefault((record.table, record.page_id), record.lsn)
            elif kind == "COMMIT":
                entry = tx_table.setdefault(record.txid, {"status": "RUNNING", "last_lsn": 0})
                entry["status"] = "COMMITTED"
                entry["commit_ts"] = record.commit_ts
                entry["last_lsn"] = record.lsn
            elif kind == "ABORT":
                entry = tx_table.setdefault(record.txid, {"status": "RUNNING", "last_lsn": 0})
                entry["status"] = "ABORTING"
                entry["last_lsn"] = record.lsn
            elif kind == "END":
                entry = tx_table.setdefault(record.txid, {"status": "RUNNING", "last_lsn": 0})
                entry["status"] = "ABORTED"
                entry["last_lsn"] = record.lsn
            elif kind == "CHECKPOINT":
                pass
            else:
                raise RecoveryError(f"Unknown WAL record type: {kind!r}")

        losers = sorted(
            txid for txid, entry in tx_table.items()
            if entry["status"] in ("RUNNING", "ABORTING")
        )
        winners = sorted(
            txid for txid, entry in tx_table.items() if entry["status"] == "COMMITTED"
        )

        # ---- Redo (repeat history) --------------------------------------
        if dirty_pages:
            redo_start_lsn = min(dirty_pages.values())
        elif last_checkpoint_index >= 0:
            redo_start_lsn = records[last_checkpoint_index].lsn
        else:
            redo_start_lsn = None

        redo_applied = 0
        redo_skipped = 0
        if redo_start_lsn is not None:
            for record in records:
                if record.type not in ("UPDATE", "CLR"):
                    continue
                if record.lsn < redo_start_lsn:
                    continue
                key = (record.table, record.page_id)
                rec_lsn = dirty_pages.get(key)
                if rec_lsn is None or record.lsn < rec_lsn:
                    continue
                storage = self._get_table(record.table)
                applied = storage.apply_image(record.page_id, record.after, record.lsn)
                if applied:
                    redo_applied += 1
                else:
                    redo_skipped += 1
                notify("redo", {"lsn": record.lsn, "applied": applied})

        # ---- Undo (losers, with CLRs) -----------------------------------
        import heapq

        heap: list[tuple[int, int]] = []
        undo_clrs = 0
        losers_undone = 0

        def finish(txid: int) -> None:
            nonlocal losers_undone
            entry = tx_table[txid]
            end_rec = self._wal.append(
                type="END", txid=txid, prev_lsn=entry["last_lsn"],
            )
            entry["last_lsn"] = end_rec.lsn
            entry["status"] = "ABORTED"
            losers_undone += 1
            notify("undo_end", {"txid": txid, "lsn": end_rec.lsn})

        for txid in losers:
            entry = tx_table[txid]
            if entry["status"] == "RUNNING":
                abort_rec = self._wal.append(
                    type="ABORT", txid=txid, prev_lsn=entry["last_lsn"],
                )
                next_lsn = abort_rec.prev_lsn
                entry["status"] = "ABORTING"
                entry["last_lsn"] = abort_rec.lsn
            else:  # ABORTING: continue from the last record already written
                next_lsn = entry["last_lsn"]
            if next_lsn:
                heapq.heappush(heap, (-next_lsn, txid))
            else:
                finish(txid)

        while heap:
            neg_lsn, txid = heapq.heappop(heap)
            current_lsn = -neg_lsn
            entry = tx_table[txid]
            record = self._wal.get(current_lsn)
            if record.txid != txid:
                raise RecoveryError("Broken prevLSN chain during recovery undo")
            if record.type == "CLR":
                next_lsn = record.undo_next_lsn
                if next_lsn:
                    heapq.heappush(heap, (-next_lsn, txid))
                else:
                    finish(txid)
            elif record.type == "ABORT":
                next_lsn = record.prev_lsn
                if next_lsn:
                    heapq.heappush(heap, (-next_lsn, txid))
                else:
                    finish(txid)
            elif record.type == "BEGIN":
                finish(txid)
            elif record.type == "UPDATE":
                clr = self._wal.append(
                    type="CLR", txid=txid, prev_lsn=entry["last_lsn"],
                    table=record.table, page_id=record.page_id,
                    after=record.before, undo_next_lsn=record.prev_lsn,
                )
                entry["last_lsn"] = clr.lsn
                self.tables[record.table].apply_image(
                    record.page_id, clr.after, clr.lsn,
                )
                undo_clrs += 1
                notify("undo_clr", {
                    "txid": txid, "lsn": clr.lsn,
                    "undo_next_lsn": record.prev_lsn,
                })
                next_lsn = record.prev_lsn
                if next_lsn:
                    heapq.heappush(heap, (-next_lsn, txid))
                else:
                    finish(txid)
            elif record.type == "COMMIT":
                raise RecoveryError("A committed transaction appeared in the loser list")
            else:
                next_lsn = record.prev_lsn
                if next_lsn:
                    heapq.heappush(heap, (-next_lsn, txid))
                else:
                    finish(txid)

        # End of recovery: make every redo/undo page image and CLR/END durable.
        self._wal.flush(force=True)
        for storage in self.tables.values():
            storage.flush()
        self._wal.flush(force=True)
        notify("post_recovery", {"duration_ms": (time.perf_counter() - started) * 1000.0})

        # Rebuild transaction status metadata from the complete log.  Every
        # transaction without a COMMIT record is now aborted (lost or undone).
        all_records = self._wal.records
        commit_ts: dict[int, int] = {}
        max_txid = 0
        for record in all_records:
            if record.txid:
                max_txid = max(max_txid, record.txid)
            if record.type == "COMMIT" and record.commit_ts is not None:
                commit_ts[record.txid] = int(record.commit_ts)
        txids = {record.txid for record in all_records if record.txid}
        self._commit_ts = commit_ts
        self._tx_status = {
            txid: (_COMMITTED if txid in commit_ts else _ABORTED) for txid in txids
        }
        self._next_txid = max_txid + 1
        self._commit_counter = max(commit_ts.values(), default=0)
        self._commit_history = []
        self._active_txs = {}
        self.recovery_stats = {
            "phases": {
                "analysis": {
                    "records_analyzed": analyzed,
                    "dirty_pages": len(dirty_pages),
                    "losers": losers,
                    "winners": winners,
                    "redo_start_lsn": redo_start_lsn,
                },
                "redo": {
                    "applied": redo_applied,
                    "skipped": redo_skipped,
                },
                "undo": {
                    "losers_undone": losers_undone,
                    "clrs_written": undo_clrs,
                },
            },
            "duration_ms": (time.perf_counter() - started) * 1000.0,
            "checkpoint_used": last_checkpoint_index >= 0,
            "checkpoint_lsn": records[last_checkpoint_index].lsn if last_checkpoint_index >= 0 else None,
            "losers": losers,
            "winners": winners,
        }
