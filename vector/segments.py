"""Vector segments: each committed batch of (row id, vector) pairs is one immutable ObjectStore object."""

import struct

import numpy as np

_HEADER = struct.Struct("<4sII")


class SegmentStore:
    def __init__(self, object_store):
        self.objects = object_store

    def write(self, ids, vectors: np.ndarray) -> str:
        ids = np.asarray(ids, dtype="<i8")
        vectors = np.ascontiguousarray(vectors, dtype="<f4")
        if vectors.shape[0] != len(ids):
            raise ValueError("one vector per id")
        return self.objects.put(_HEADER.pack(b"VSG1", len(ids), vectors.shape[1]) + ids.tobytes() + vectors.tobytes())

    def read(self, segment_id: str) -> tuple[np.ndarray, np.ndarray]:
        data = self.objects.get(segment_id)
        magic, count, dim = _HEADER.unpack_from(data)
        if magic != b"VSG1":
            raise ValueError("not a vector segment")
        start = _HEADER.size
        ids = np.frombuffer(data, dtype="<i8", count=count, offset=start)
        vectors = np.frombuffer(data, dtype="<f4", count=count * dim, offset=start + 8 * count)
        return ids.copy(), vectors.reshape(count, dim).copy()
