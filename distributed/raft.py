"""Persistent Raft peer and its local M4 state machine."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path

from transactions import Database, IsolationLevel

from .model import Layout, Record, Write, nearest, storage_row, write_json


@dataclass(frozen=True)
class Entry:
    term: int
    request_id: str | None = None
    writes: tuple[Write, ...] = ()

    @classmethod
    def load(cls, value):
        return cls(
            value["term"],
            value["request_id"],
            tuple(
                Write(item["key"], item["value"], None if item["vector"] is None else tuple(item["vector"]))
                for item in value["writes"]
            ),
        )


@dataclass(frozen=True)
class Status:
    term: int
    last_index: int
    last_term: int
    committed: int
    applied: int


@dataclass(frozen=True)
class AppendResult:
    term: int
    matched: int | None
    next_index: int


class MaterializedShards:
    """Append committed changes and their replay index in the same M4 transaction."""

    def __init__(self, path: Path, layout: Layout, node: int):
        self.layout = layout
        self.node = node
        self.records: dict[int, dict[str, Record]] = {
            shard: {} for shard in range(layout.shards) if node in layout.placement(shard)
        }
        self.db = Database(path, default_isolation=IsolationLevel.READ_COMMITTED)
        try:
            for name, columns in (
                ("m5_rows", ("shard", "key", "value", "vector")),
                ("m5_progress", ("log_index",)),
            ):
                if name not in self.db.list_tables():
                    self.db.create_table(name, columns)
            with self.db.transaction() as tx:
                for _, (shard, key, value, vector) in tx.scan("m5_rows"):
                    parsed = None if vector is None else tuple(json.loads(vector))
                    self._update(shard, Write(key, value, parsed))
                self.applied = max((row[0] for _, row in tx.scan("m5_progress")), default=0)
        except BaseException:
            self.db.close()
            raise

    def _update(self, shard: int, write: Write) -> None:
        rows = self.records[shard]
        if write.value is None:
            rows.pop(write.key, None)
        else:
            rows[write.key] = Record(write.key, write.value, write.vector)

    def apply(self, log: list[Entry], committed: int) -> None:
        if committed == self.applied:
            return
        if committed < self.applied:
            raise RuntimeError("M4 materialization is ahead of the durable Raft decision")
        changes = []
        for entry in log[self.applied:committed]:
            for write in entry.writes:
                shard = self.layout.shard(write.key)
                if shard in self.records:
                    changes.append((shard, write))
        with self.db.transaction() as tx:
            for shard, write in changes:
                tx.insert("m5_rows", storage_row(shard, write))
            tx.insert("m5_progress", (committed,))
        for shard, write in changes:
            self._update(shard, write)
        self.applied = committed


class RaftPeer:
    """A node owns its vote, independent durable log and assigned shard copies."""

    def __init__(self, path: Path, layout: Layout, node: int):
        path.mkdir(parents=True, exist_ok=True)
        self.path = path / "raft.json"
        self.term = 0
        self.vote = None
        self.committed = 0
        self.log: list[Entry] = []
        if self.path.exists():
            state = json.loads(self.path.read_text(encoding="utf-8"))
            self.term = state["term"]
            self.vote = state["vote"]
            self.committed = state["committed"]
            self.log = [Entry.load(entry) for entry in state["log"]]
            if not 0 <= self.committed <= len(self.log):
                raise RuntimeError("invalid persisted commit index")
        self.machine = MaterializedShards(path / "db", layout, node)
        try:
            self.apply()
        except BaseException:
            self.close()
            raise

    def _save(self) -> None:
        write_json(self.path, {
            "term": self.term,
            "vote": self.vote,
            "committed": self.committed,
            "log": [asdict(entry) for entry in self.log],
        })

    def _term_at(self, index: int) -> int:
        return self.log[index - 1].term if index else 0

    def status(self) -> Status:
        return Status(self.term, len(self.log), self._term_at(len(self.log)), self.committed,
                      self.machine.applied)

    def start_election(self, node: int) -> Status:
        self.term += 1
        self.vote = node
        self._save()
        return self.status()

    def request_vote(self, term: int, candidate: int, last_index: int, last_term: int) -> tuple[int, bool]:
        if term < self.term:
            return self.term, False
        changed = term > self.term
        if changed:
            self.term = term
            self.vote = None
        up_to_date = (last_term, last_index) >= (self._term_at(len(self.log)), len(self.log))
        granted = self.vote in (None, candidate) and up_to_date
        if granted and self.vote != candidate:
            self.vote = candidate
            changed = True
        if changed:
            self._save()
        return self.term, granted

    def observe_term(self, term: int) -> None:
        if term > self.term:
            self.term = term
            self.vote = None
            self._save()

    def append_local(self, term: int, entry: Entry) -> int:
        if term != self.term or entry.term != term:
            raise RuntimeError("leader is not in the active term")
        self.log.append(entry)
        self._save()
        return len(self.log)

    def suffix(self, next_index: int) -> tuple[int, tuple[Entry, ...]]:
        return self._term_at(next_index - 1), tuple(self.log[next_index - 1:])

    def append_entries(self, term: int, prev_index: int, prev_term: int,
                       entries: tuple[Entry, ...], leader_commit: int) -> AppendResult:
        if term < self.term:
            return AppendResult(self.term, None, len(self.log) + 1)
        self.observe_term(term)
        if prev_index > len(self.log):
            return AppendResult(self.term, None, len(self.log) + 1)
        if self._term_at(prev_index) != prev_term:
            conflict_term = self._term_at(prev_index)
            first = prev_index
            while first > 1 and self._term_at(first - 1) == conflict_term:
                first -= 1
            return AppendResult(self.term, None, first)

        changed = False
        for index, entry in enumerate(entries, start=prev_index + 1):
            if index <= len(self.log) and self._term_at(index) == entry.term:
                if self.log[index - 1] != entry:
                    raise RuntimeError("different Raft entries at the same index and term")
                continue
            if index <= self.committed:
                raise RuntimeError("attempt to replace a committed Raft entry")
            self.log[index - 1:] = entries[index - prev_index - 1:]
            changed = True
            break
        matched = prev_index + len(entries)
        commit = max(self.committed, min(leader_commit, matched))
        if changed or commit != self.committed:
            self.committed = commit
            self._save()
        return AppendResult(self.term, matched, matched + 1)

    def commit(self, term: int, index: int) -> None:
        if term != self.term or not self.committed <= index <= len(self.log) or self._term_at(index) != term:
            raise RuntimeError("leader can only advance commit using an entry from its own term")
        if index > self.committed:
            self.committed = index
            self._save()

    def request(self, request_id: str) -> tuple[int, Entry] | None:
        return next(((index, entry) for index, entry in enumerate(self.log, 1)
                     if entry.request_id == request_id), None)

    def apply(self) -> None:
        self.machine.apply(self.log, self.committed)

    def shard_records(self, shard: int, index: int, keys=None) -> tuple[Record, ...]:
        if self.machine.applied < index:
            raise RuntimeError("node has not applied the read index")
        records = self.machine.records[shard]
        return tuple(records.values()) if keys is None else tuple(records[key] for key in keys if key in records)

    def search(self, shard: int, index: int, query, k: int, metric: str):
        return nearest(self.shard_records(shard, index), query, k, metric)

    def close(self, crash=False) -> None:
        if crash:
            self.machine.db.simulate_crash()
        else:
            self.machine.db.close()
