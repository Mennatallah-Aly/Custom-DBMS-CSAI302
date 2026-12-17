"""Shard routing, Raft orchestration and the consensus-backed transaction API."""

from contextlib import ExitStack
from dataclasses import asdict
from heapq import nsmallest
import json
import math
import os
from pathlib import Path
from threading import RLock
from uuid import uuid4

from .model import Layout, OutcomeUnknown, Record, SearchHit, Unavailable, write_json
from .raft import Entry
from .transport import PeerEndpoint


def _lock_directory(root):
    handle = (root / "cluster.lock").open("a+b")
    try:
        if os.name == "nt":
            import msvcrt

            if handle.tell() == 0:
                handle.write(b"0")
                handle.flush()
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        handle.close()
        raise RuntimeError("cluster directory is already in use or cannot be locked") from exc
    return handle


class Cluster:
    """Run a fixed group. One committed log entry is one cross-shard transaction."""

    def __init__(self, root, *, nodes=3, shards=3, replicas=None, dimension=3, processes=True):
        if replicas is None and type(nodes) is int and 1 <= nodes <= 15:
            replicas = nodes // 2 + 1
        self.layout = Layout(nodes, shards, replicas, dimension)
        root = Path(root).resolve()
        root.mkdir(parents=True, exist_ok=True)
        self._lock = RLock()
        self._lease = _lock_directory(root)
        self._peers = [
            PeerEndpoint(root / f"node-{node}", self.layout, node, processes)
            for node in range(nodes)
        ]
        self._blocked: set[tuple[int, int]] = set()
        self._leader: int | None = None
        self._leader_term = 0
        self._next: dict[int, int] = {}
        self._quorum = nodes // 2 + 1
        try:
            config = root / "cluster.json"
            expected = {"version": 1, **asdict(self.layout)}
            if config.exists():
                if json.loads(config.read_text(encoding="utf-8")) != expected:
                    raise ValueError("configuration differs from the persisted cluster layout")
            else:
                write_json(config, expected)
            for peer in self._peers:
                peer.start()
        except BaseException:
            self.close()
            raise

    @property
    def leader(self) -> int | None:
        return self._leader

    def _endpoint(self, node):
        if self._lease.closed:
            raise RuntimeError("cluster is closed")
        if type(node) is not int or not 0 <= node < len(self._peers):
            raise ValueError("unknown node")
        return self._peers[node]

    def _call(self, node, method, *args):
        peer = self._endpoint(node)
        try:
            return peer.call(method, *args)
        except (Unavailable, OSError) as exc:
            peer.stop(crash=True)
            raise Unavailable(f"node {node} is unavailable") from exc

    def close(self):
        with self._lock, ExitStack() as cleanup:
            cleanup.callback(self._lease.close)
            for peer in self._peers:
                cleanup.callback(peer.stop)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def stop_node(self, node: int, *, crash=True) -> None:
        with self._lock:
            self._endpoint(node).stop(crash)
            if node == self._leader:
                self._leader = None

    def start_node(self, node: int) -> None:
        with self._lock:
            self._endpoint(node).start()

    def partition(self, *groups) -> None:
        """Replace the link map with the given disjoint connected groups."""
        with self._lock:
            group_ids = {}
            for index, group in enumerate(groups):
                for node in group:
                    self._endpoint(node)
                    if node in group_ids:
                        raise ValueError("node appears in multiple partition groups")
                    group_ids[node] = index
            if len(group_ids) != self.layout.nodes:
                raise ValueError("partition must include every node exactly once")
            self._blocked = {
                (a, b) for a in group_ids for b in group_ids
                if group_ids[a] != group_ids[b]
            }

    def heal(self) -> None:
        with self._lock:
            self._blocked.clear()

    def _reachable(self, node):
        return [
            other for other, peer in enumerate(self._peers)
            if peer.running and (node, other) not in self._blocked
        ]

    def elect(self, node: int) -> bool:
        """Trigger a deterministic election and commit a new-term barrier."""
        with self._lock:
            peers = self._reachable(node)
            if not self._endpoint(node).running or len(peers) < self._quorum:
                return False
            candidate = self._call(node, "start_election", node)
            votes = 1
            observed = candidate.term
            for other in peers:
                if other == node:
                    continue
                try:
                    term, granted = self._call(other, "request_vote", candidate.term, node,
                                               candidate.last_index, candidate.last_term)
                except Unavailable:
                    continue
                observed = max(observed, term)
                votes += granted
            if votes < self._quorum or observed > candidate.term:
                self._call(node, "observe_term", observed)
                return False

            self._leader = node
            self._leader_term = candidate.term
            self._next = {other: candidate.last_index + 1 for other in range(self.layout.nodes)}
            self._call(node, "append_local", candidate.term, Entry(candidate.term))
            try:
                self._synchronize()
            except Unavailable:
                self._leader = None
                return False
            return True

    def _ensure_leader(self) -> int:
        if self._lease.closed:
            raise RuntimeError("cluster is closed")
        if (self._leader is not None and self._peers[self._leader].running
                and len(self._reachable(self._leader)) >= self._quorum):
            return self._leader
        self._leader = None
        candidates = []
        for node, peer in enumerate(self._peers):
            if peer.running and len(self._reachable(node)) >= self._quorum:
                try:
                    state = self._call(node, "status")
                except Unavailable:
                    continue
                candidates.append((state.term, state.last_term, state.last_index, -node))
        for *_, negative_node in sorted(candidates, reverse=True):
            if self.elect(-negative_node):
                return -negative_node
        raise Unavailable("no Raft leader can obtain a majority")

    def _replicate(self, leader, follower, state):
        next_index = self._next[follower]
        while True:
            prev_term, entries = self._call(leader, "suffix", next_index)
            reply = self._call(follower, "append_entries", state.term, next_index - 1,
                               prev_term, entries, state.committed)
            if reply.term > state.term:
                self._call(leader, "observe_term", reply.term)
                self._leader = None
                raise Unavailable("leader encountered a newer Raft term")
            if reply.matched is not None:
                self._next[follower] = reply.next_index
                return reply.matched
            next_index = max(1, min(next_index - 1, reply.next_index))

    def _synchronize(self, crash_after_decision=False):
        leader = self._leader
        state = self._call(leader, "status")
        if state.term != self._leader_term:
            self._leader = None
            raise Unavailable("the elected leader stepped down")
        matched = [leader]
        for follower in self._reachable(leader):
            if follower == leader:
                continue
            try:
                if self._replicate(leader, follower, state) == state.last_index:
                    matched.append(follower)
            except Unavailable:
                if self._leader is None or not self._peers[leader].running:
                    raise
        if len(matched) < self._quorum:
            raise Unavailable("Raft log did not reach a majority")

        if state.last_index > state.committed:
            self._call(leader, "commit", state.term, state.last_index)
            state = self._call(leader, "status")
            if crash_after_decision:
                self.stop_node(leader)
                self._leader = None
                raise Unavailable("leader stopped after the durable decision and before publication")
            # Only peers that matched the log may be sent this commit index.
            for follower in matched[1:]:
                try:
                    self._replicate(leader, follower, state)
                except Unavailable:
                    if self._leader is None or not self._peers[leader].running:
                        raise

        applied = []
        for node in matched:
            try:
                self._call(node, "apply")
            except Unavailable:
                continue
            applied.append(node)
        if leader not in applied:
            self._leader = None
            raise Unavailable("the leader could not materialize the committed prefix")
        return state.committed, applied

    def _ready(self):
        self._ensure_leader()
        try:
            return self._synchronize()
        except Unavailable:
            self._leader = None
            self._ensure_leader()
            return self._synchronize()

    def _host(self, shard, available):
        for node in self.layout.placement(shard):
            if node in available:
                return node
        raise Unavailable(f"no up-to-date copy of shard {shard} is reachable")

    def transact(self, writes, *, request_id=None, crash_after_decision=False) -> int:
        """Atomically commit blind writes, returning their one-based Raft log index."""
        clean = tuple(self.layout.normalize_write(write) for write in writes)
        if not clean or len({write.key for write in clean}) != len(clean):
            raise ValueError("transactions require one or more distinct keys")
        if request_id is None:
            request_id = uuid4().hex
        if not isinstance(request_id, str) or not request_id or len(request_id.encode("utf-8")) > 128:
            raise ValueError("request_id must contain 1 to 128 UTF-8 bytes")
        shards = {self.layout.shard(write.key) for write in clean}
        with self._lock:
            _, available = self._ready()
            for shard in shards:
                self._host(shard, available)
            leader = self._leader
            existing = self._call(leader, "request", request_id)
            if existing is not None:
                index, original = existing
                if original.writes != clean:
                    raise ValueError("request_id already belongs to different writes")
                return index
            state = self._call(leader, "status")
            try:
                index = self._call(leader, "append_local", state.term, Entry(state.term, request_id, clean))
                _, applied = self._synchronize(crash_after_decision)
                for shard in shards:
                    self._host(shard, applied)
            except Unavailable as exc:
                raise OutcomeUnknown(request_id) from exc
            return index

    def get_many(self, keys) -> tuple[Record | None, ...]:
        """Read all requested keys from a single committed cluster snapshot."""
        keys = tuple(keys)
        by_shard: dict[int, set[str]] = {}
        for key in keys:
            by_shard.setdefault(self.layout.shard(key), set()).add(key)
        with self._lock:
            index, peers = self._ready()
            found = {}
            for shard, group in by_shard.items():
                rows = self._call(self._host(shard, peers), "shard_records", shard, index, group)
                found.update((row.key, row) for row in rows)
            return tuple(found.get(key) for key in keys)

    def scan(self) -> tuple[Record, ...]:
        """Full scan over one current copy of every shard."""
        with self._lock:
            index, peers = self._ready()
            rows = (
                row for shard in range(self.layout.shards)
                for row in self._call(self._host(shard, peers), "shard_records", shard, index)
            )
            return tuple(sorted(rows, key=lambda row: row.key))

    def search(self, query, k: int, *, metric="euclidean") -> tuple[SearchHit, ...]:
        """Merge the exact local top-k from each shard into a global result."""
        query = self.layout.vector(query)
        if type(k) is not int or k <= 0:
            raise ValueError("k must be a positive integer")
        if metric not in ("cosine", "euclidean"):
            raise ValueError("metric must be cosine or euclidean")
        if metric == "cosine" and not math.hypot(*query):
            raise ValueError("cosine queries require a nonzero vector")
        with self._lock:
            index, peers = self._ready()
            hits = (
                hit for shard in range(self.layout.shards)
                for hit in self._call(self._host(shard, peers), "search", shard, index, query, k, metric)
            )
            return tuple(nsmallest(k, hits, key=lambda hit: (hit.distance, hit.record.key)))

    def replica_snapshot(self, node: int, shard: int) -> tuple[Record, ...]:
        """Diagnostic local snapshot, potentially stale until catch-up."""
        with self._lock:
            return self._call(node, "shard_records", shard, 0)

    def status(self) -> dict:
        """Inspect live terms, progress, shard placement and OS process IDs."""
        with self._lock:
            online = {}
            for node, peer in enumerate(self._peers):
                if peer.running:
                    try:
                        online[node] = {"pid": peer.pid, **asdict(self._call(node, "status"))}
                    except Unavailable:
                        continue
            return {
                "leader": self._leader,
                "quorum": self._quorum,
                "nodes": online,
                "placement": {shard: self.layout.placement(shard) for shard in range(self.layout.shards)},
            }
