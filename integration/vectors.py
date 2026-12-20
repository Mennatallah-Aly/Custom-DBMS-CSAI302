"""Vector columns for IntegratedDB: embeddings in ObjectStore segments, one IVF index per table.

The M4 row keeps only its segment id (column `vec_segment`), so the WAL decides which vector is
current. The IVF index is derived: loaded from a snapshot when it matches the rows, else rebuilt.
"""

import hashlib
import json

import numpy as np

from storage.object_store import ObjectStore
from vector.ivf import IVFIndex
from vector.segments import SegmentStore

SEGMENT_COLUMN = "vec_segment"


def _fingerprint(pairs) -> str:
    return hashlib.blake2b(json.dumps(sorted(pairs)).encode(), digest_size=16).hexdigest()


class VectorColumns:
    def __init__(self, meta: dict, root):
        self.meta = meta.setdefault("vectors", {})
        self.segments = SegmentStore(ObjectStore(root))
        self.indexes: dict[str, IVFIndex] = {}
        self.source: dict[str, str] = {}

    def text_position(self, table: str, columns) -> int | None:
        entry = self.meta.get(table)
        return None if entry is None else list(columns).index(entry["column"])

    def register(self, table: str, column: str, manifest: dict) -> None:
        self.meta[table] = {"column": column, "dimension": manifest["dimension"], "model": manifest}
        self.indexes[table] = IVFIndex(manifest["dimension"])
        self.source[table] = "new"

    def check_model(self, manifest: dict) -> None:
        for table, entry in self.meta.items():
            stored = entry["model"]
            if (stored["model_id"], stored["dimension"]) != (manifest["model_id"], manifest["dimension"]):
                raise ValueError(f"{table} vectors were built with {stored['model_id']} "
                                 f"({stored['dimension']} dims), not {manifest['model_id']}")

    def open(self, tx) -> None:
        for table, entry in self.meta.items():
            pairs = [(row_id, values[-1]) for row_id, values in tx.scan(table)]
            snapshot = entry.get("snapshot")
            if snapshot and snapshot["fingerprint"] == _fingerprint(pairs):
                self.indexes[table] = IVFIndex.from_bytes(self.segments.objects.get(snapshot["object"]))
                self.source[table] = "snapshot"
            else:
                self.indexes[table] = self._rebuild(entry["dimension"], pairs)
                self.source[table] = "rebuild"

    def _rebuild(self, dim: int, pairs) -> IVFIndex:
        index = IVFIndex(dim)
        by_segment: dict[str, set[int]] = {}
        for row_id, segment in pairs:
            by_segment.setdefault(segment, set()).add(row_id)
        ids, vectors = [], []
        for segment, live in by_segment.items():
            segment_ids, segment_vectors = self.segments.read(segment)
            keep = np.isin(segment_ids, list(live))
            ids.append(segment_ids[keep])
            vectors.append(segment_vectors[keep])
        if ids:
            index.add(np.concatenate(ids), np.concatenate(vectors))
        return index

    def flush(self, tx, pending: dict[str, dict[int, str]], get_embedder) -> list[tuple[str, list[int], np.ndarray]]:
        """Before commit: embed pending texts, write one segment per table, point rows at it."""
        adds = []
        for table, texts in pending.items():
            if not texts:
                continue
            ids = sorted(texts)
            vectors = get_embedder().embed([texts[i] for i in ids])
            segment = self.segments.write(ids, vectors)
            for row_id in ids:
                tx.update(table, row_id, {SEGMENT_COLUMN: segment})
            adds.append((table, ids, vectors))
        return adds

    def apply(self, adds, removes) -> None:
        """After commit: update the in-memory indexes."""
        by_table: dict[str, list[int]] = {}
        for table, row_id in removes:
            by_table.setdefault(table, []).append(row_id)
        for table, row_ids in by_table.items():
            self.indexes[table].remove(row_ids)
        for table, ids, vectors in adds:
            index = self.indexes[table]
            index.add(ids, vectors)
            if index.needs_retrain:
                index.retrain()

    def save_snapshot(self, tx) -> None:
        for table, entry in self.meta.items():
            pairs = [(row_id, values[-1]) for row_id, values in tx.scan(table)]
            entry["snapshot"] = {"object": self.segments.objects.put(self.indexes[table].to_bytes()),
                                 "fingerprint": _fingerprint(pairs)}
