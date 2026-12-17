"""The fixed cluster layout and the records sent through consensus."""

from dataclasses import dataclass
from heapq import nsmallest
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

from transactions.storage import encode_chain


class Unavailable(RuntimeError):
    """A quorum or a current copy of a required shard cannot be reached."""


class OutcomeUnknown(Unavailable):
    """The write may have committed. Retry the same request ID and writes."""

    def __init__(self, request_id: str):
        self.request_id = request_id
        super().__init__(f"outcome unknown for request {request_id}; retry the same ID")


@dataclass(frozen=True)
class Write:
    """Put a text value with an optional vector, or delete a key with None."""

    key: str
    value: str | None
    vector: tuple[float, ...] | None = None


@dataclass(frozen=True)
class Record:
    key: str
    value: str
    vector: tuple[float, ...] | None


@dataclass(frozen=True)
class SearchHit:
    record: Record
    distance: float


@dataclass(frozen=True)
class Layout:
    nodes: int
    shards: int
    replicas: int
    dimension: int

    def __post_init__(self):
        if type(self.nodes) is not int or not 1 <= self.nodes <= 15:
            raise ValueError("nodes must be between 1 and 15")
        if type(self.shards) is not int or not 1 <= self.shards <= 256:
            raise ValueError("shards must be between 1 and 256")
        if type(self.replicas) is not int or not 1 <= self.replicas <= self.nodes:
            raise ValueError("replicas must be between 1 and the node count")
        if type(self.dimension) is not int or not 1 <= self.dimension <= 64:
            raise ValueError("vector dimension must be between 1 and 64")

    def shard(self, key: str) -> int:
        if not isinstance(key, str) or not key or len(key.encode("utf-8")) > 256:
            raise ValueError("key must contain 1 to 256 UTF-8 bytes")
        digest = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
        return int.from_bytes(digest, "big") % self.shards

    def placement(self, shard: int) -> tuple[int, ...]:
        if type(shard) is not int or not 0 <= shard < self.shards:
            raise ValueError("unknown shard")
        return tuple((shard + offset) % self.nodes for offset in range(self.replicas))

    def vector(self, values) -> tuple[float, ...]:
        vector = tuple(values)
        if len(vector) != self.dimension:
            raise ValueError(f"vectors must have {self.dimension} coordinates")
        if any(type(value) not in (int, float) or not -1e150 <= value <= 1e150 for value in vector):
            raise ValueError("vector coordinates must be finite numbers within +/- 1e150")
        return tuple(float(value) for value in vector)

    def normalize_write(self, write: Write) -> Write:
        if not isinstance(write, Write):
            raise TypeError("transactions accept Write objects")
        shard = self.shard(write.key)
        if write.value is not None and not isinstance(write.value, str):
            raise TypeError("values must be text or None")
        if write.value is None and write.vector is not None:
            raise ValueError("a deletion cannot carry a vector")
        vector = None if write.vector is None else self.vector(write.vector)
        clean = Write(write.key, write.value, vector)
        # Bound the actual serialized M4 row before it can enter the Raft log.
        encode_chain([[2**63 - 1, 0, list(storage_row(shard, clean))]])
        return clean


def storage_row(shard: int, write: Write) -> tuple:
    vector = None if write.vector is None else json.dumps(write.vector, separators=(",", ":"))
    return (shard, write.key, write.value, vector)


def write_json(path: Path, data) -> None:
    """Publish a replacement file after flushing it to stable storage."""
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}-", suffix=".tmp")
    pending = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(data, handle, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(pending, path)
        if os.name == "posix":
            dir_fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
    finally:
        pending.unlink(missing_ok=True)


def nearest(records, query: tuple[float, ...], k: int, metric: str) -> list[SearchHit]:
    """Rank one shard's vectors with a deterministic tie-break by key."""
    if metric == "cosine":
        query_norm = math.hypot(*query)

        def distance(vector):
            norm = math.hypot(*vector)
            if not norm:
                return 1.0
            similarity = math.fsum((a / query_norm) * (b / norm) for a, b in zip(query, vector))
            return 1.0 - max(-1.0, min(1.0, similarity))
    else:
        def distance(vector):
            return math.dist(query, vector)

    scored = (
        SearchHit(record, distance(record.vector))
        for record in records
        if record.vector is not None
    )
    return nsmallest(k, scored, key=lambda hit: (hit.distance, hit.record.key))
