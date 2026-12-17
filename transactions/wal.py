"""Write-ahead log used by ARIES recovery.

Records are newline-delimited JSON envelopes with a CRC32 checksum.  Page
images are stored as base64 strings.  A torn or corrupt trailing line (the
classic crash artifact) is discarded on open; everything before it is valid.

``append`` writes the record immediately to the OS through an unbuffered file
handle, but does not force it to stable storage.  ``flush(force=True)`` calls
``os.fsync``.  The WAL rule is enforced by ``WALDisk.write_page``: a data page
is never written before the log has been forced, and commit/abort force the log
before reporting durability.
"""

import base64
import json
import os
import threading
import zlib
from dataclasses import dataclass, field
from pathlib import Path

from .errors import RecoveryError


def _b64(data: bytes | None) -> str | None:
    if data is None:
        return None
    return base64.b64encode(data).decode("ascii")


def _unb64(text: str | None) -> bytes | None:
    if text is None:
        return None
    return base64.b64decode(text.encode("ascii"))


@dataclass
class LogRecord:
    lsn: int
    type: str
    txid: int
    prev_lsn: int = 0
    table: str | None = None
    page_id: int | None = None
    before: bytes | None = None
    after: bytes | None = None
    undo_next_lsn: int = 0
    commit_ts: int | None = None
    active_txs: dict[int, int] = field(default_factory=dict)

    def payload(self) -> dict:
        data: dict = {
            "lsn": self.lsn,
            "type": self.type,
            "txid": self.txid,
            "prev_lsn": self.prev_lsn,
        }
        if self.table is not None:
            data["table"] = self.table
        if self.page_id is not None:
            data["page_id"] = self.page_id
        if self.before is not None:
            data["before"] = _b64(self.before)
        if self.after is not None:
            data["after"] = _b64(self.after)
        if self.undo_next_lsn:
            data["undo_next_lsn"] = self.undo_next_lsn
        if self.commit_ts is not None:
            data["commit_ts"] = self.commit_ts
        if self.type == "CHECKPOINT":
            data["active_txs"] = {str(k): v for k, v in self.active_txs.items()}
        return data

    @classmethod
    def from_payload(cls, data: dict) -> "LogRecord":
        try:
            lsn = int(data["lsn"])
            kind = str(data["type"])
            txid = int(data["txid"])
        except (KeyError, TypeError, ValueError) as exc:
            raise RecoveryError("Malformed WAL record") from exc
        active = data.get("active_txs") or {}
        if not isinstance(active, dict):
            raise RecoveryError("Malformed checkpoint active transaction table")
        return cls(
            lsn=lsn,
            type=kind,
            txid=txid,
            prev_lsn=int(data.get("prev_lsn", 0)),
            table=data.get("table"),
            page_id=int(data["page_id"]) if data.get("page_id") is not None else None,
            before=_unb64(data.get("before")),
            after=_unb64(data.get("after")),
            undo_next_lsn=int(data.get("undo_next_lsn", 0)),
            commit_ts=int(data["commit_ts"]) if data.get("commit_ts") is not None else None,
            active_txs={int(k): int(v) for k, v in active.items()},
        )


def _checksum(record: dict) -> int:
    body = json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return zlib.crc32(body.encode("utf-8")) & 0xFFFFFFFF


class WriteAheadLog:
    """Append-only, checksummed transaction log ordered by a global LSN."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self.path.touch()
        self._lock = threading.RLock()
        # Unbuffered: append() immediately reaches the OS; only flush(force=True)
        # fsyncs.  Process crashes therefore preserve written log records.
        self._file = open(self.path, "r+b", buffering=0)
        self.records: list[LogRecord] = []
        self.by_lsn: dict[int, LogRecord] = {}
        self._load_and_repair_tail()
        self.next_lsn = (max(self.by_lsn) + 1) if self.by_lsn else 1
        self._closed = False

    def _load_and_repair_tail(self) -> None:
        raw = self._file.read()
        offset = 0
        good_offset = 0
        for line in raw.splitlines(keepends=True):
            if not line.strip():
                offset += len(line)
                continue
            try:
                envelope = json.loads(line.decode("utf-8"))
                if not isinstance(envelope, dict) or "record" not in envelope or "crc" not in envelope:
                    raise ValueError("missing envelope fields")
                payload = envelope["record"]
                if not isinstance(payload, dict):
                    raise ValueError("record is not an object")
                if _checksum(payload) != int(envelope["crc"]):
                    raise ValueError("checksum mismatch")
                rec = LogRecord.from_payload(payload)
                if rec.lsn in self.by_lsn:
                    raise ValueError("duplicate LSN")
            except Exception:
                # Only the trailing piece can be torn by a crash.  Stop at the
                # last intact record and truncate the damaged tail.
                break
            self.records.append(rec)
            self.by_lsn[rec.lsn] = rec
            offset += len(line)
            good_offset = offset
        if good_offset < len(raw):
            self._file.truncate(good_offset)
        self._file.seek(0, os.SEEK_END)

    def append(
        self,
        *,
        type: str,
        txid: int,
        prev_lsn: int = 0,
        table: str | None = None,
        page_id: int | None = None,
        before: bytes | None = None,
        after: bytes | None = None,
        undo_next_lsn: int = 0,
        commit_ts: int | None = None,
        active_txs: dict[int, int] | None = None,
    ) -> LogRecord:
        with self._lock:
            if self._closed:
                raise RecoveryError("WAL is closed")
            rec = LogRecord(
                lsn=self.next_lsn,
                type=type,
                txid=txid,
                prev_lsn=prev_lsn,
                table=table,
                page_id=page_id,
                before=before,
                after=after,
                undo_next_lsn=undo_next_lsn,
                commit_ts=commit_ts,
                active_txs=dict(active_txs or {}),
            )
            payload = rec.payload()
            envelope = {"crc": _checksum(payload), "record": payload}
            line = json.dumps(envelope, separators=(",", ":"), ensure_ascii=False) + "\n"
            self._file.seek(0, os.SEEK_END)
            self._file.write(line.encode("utf-8"))
            self.next_lsn += 1
            self.records.append(rec)
            self.by_lsn[rec.lsn] = rec
            return rec

    def flush(self, force: bool = True) -> None:
        with self._lock:
            if self._closed:
                return
            self._file.flush()
            if force:
                os.fsync(self._file.fileno())

    def get(self, lsn: int) -> LogRecord:
        try:
            return self.by_lsn[lsn]
        except KeyError:
            raise RecoveryError(f"Unknown LSN {lsn}") from None

    def close(self, force: bool = True) -> None:
        with self._lock:
            if self._closed:
                return
            if force:
                self.flush(force=True)
            self._file.close()
            self._closed = True
