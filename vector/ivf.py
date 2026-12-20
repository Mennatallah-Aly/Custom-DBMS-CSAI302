"""IVF-Flat: k-means centroids, one inverted list (ids + vectors) per centroid, probe the nearest lists."""

import io

import numpy as np

from vector.exact import top_k


class IVFIndex:
    def __init__(self, dim: int, nlist: int = 64, nprobe: int = 8, seed: int = 302):
        self.dim, self.nlist, self.nprobe, self.seed = dim, nlist, nprobe, seed
        self.centroids = np.empty((0, dim), dtype=np.float32)
        self.list_ids: list[np.ndarray] = []
        self.list_vectors: list[np.ndarray] = []
        self.trained_count = 0
        self._where: dict[int, int] = {}  # id -> list number

    def __len__(self) -> int:
        return len(self._where)

    @property
    def needs_retrain(self) -> bool:
        return self.trained_count > 0 and len(self) >= 2 * self.trained_count

    def train(self, vectors: np.ndarray, iterations: int = 10) -> None:
        """k-means on `vectors`; existing entries are re-assigned to the new lists."""
        vectors = np.asarray(vectors, dtype=np.float32)
        old_ids = np.concatenate(self.list_ids) if self.list_ids else np.empty(0, dtype=np.int64)
        old_vectors = np.concatenate(self.list_vectors) if self.list_vectors else np.empty((0, self.dim), np.float32)
        rng = np.random.default_rng(self.seed)
        count = min(self.nlist, len(vectors))
        centroids = vectors[rng.choice(len(vectors), count, replace=False)].copy()
        for _ in range(iterations):
            assign = np.argmax(vectors @ centroids.T, axis=1)
            for c in range(count):
                members = vectors[assign == c]
                if len(members):
                    mean = members.mean(axis=0)
                    centroids[c] = mean / (np.linalg.norm(mean) or 1.0)
        self.centroids = centroids
        self.list_ids = [np.empty(0, dtype=np.int64) for _ in range(count)]
        self.list_vectors = [np.empty((0, self.dim), dtype=np.float32) for _ in range(count)]
        self._where = {}
        self.trained_count = len(vectors)
        if len(old_ids):
            self.add(old_ids, old_vectors)

    def add(self, ids, vectors) -> None:
        ids = np.asarray(ids, dtype=np.int64)
        vectors = np.asarray(vectors, dtype=np.float32).reshape(len(ids), self.dim)
        if len(ids) == 0:
            return
        if not len(self.centroids):
            self.train(vectors)
        self.remove([i for i in ids.tolist() if i in self._where])
        assign = np.argmax(vectors @ self.centroids.T, axis=1)
        for c in np.unique(assign):
            mask = assign == c
            self.list_ids[c] = np.concatenate([self.list_ids[c], ids[mask]])
            self.list_vectors[c] = np.concatenate([self.list_vectors[c], vectors[mask]])
            self._where.update((int(i), int(c)) for i in ids[mask])

    def remove(self, ids) -> None:
        by_list: dict[int, list[int]] = {}
        for i in ids:
            c = self._where.pop(int(i), None)
            if c is not None:
                by_list.setdefault(c, []).append(int(i))
        for c, gone in by_list.items():
            keep = ~np.isin(self.list_ids[c], gone)
            self.list_ids[c], self.list_vectors[c] = self.list_ids[c][keep], self.list_vectors[c][keep]

    def search(self, query, k: int, nprobe: int | None = None, allowed: set[int] | None = None):
        if not len(self):
            return []
        query = np.asarray(query, dtype=np.float32)
        probes = np.argsort(-(self.centroids @ query))[:nprobe or self.nprobe]
        ids = np.concatenate([self.list_ids[c] for c in probes])
        vectors = np.concatenate([self.list_vectors[c] for c in probes])
        if allowed is not None:
            mask = np.isin(ids, np.fromiter(allowed, dtype=np.int64, count=len(allowed)))
            ids, vectors = ids[mask], vectors[mask]
        return top_k(vectors @ query, ids, k) if len(ids) else []

    def to_bytes(self) -> bytes:
        sizes = np.array([len(ids) for ids in self.list_ids], dtype=np.int64)
        buffer = io.BytesIO()
        np.savez(buffer, params=np.array([self.dim, self.nlist, self.nprobe, self.seed, self.trained_count]),
                 centroids=self.centroids, sizes=sizes,
                 ids=np.concatenate(self.list_ids) if self.list_ids else np.empty(0, np.int64),
                 vectors=np.concatenate(self.list_vectors) if self.list_vectors else self.centroids[:0])
        return buffer.getvalue()

    @classmethod
    def from_bytes(cls, data: bytes) -> "IVFIndex":
        arrays = np.load(io.BytesIO(data))
        dim, nlist, nprobe, seed, trained = (int(v) for v in arrays["params"])
        index = cls(dim, nlist, nprobe, seed)
        index.centroids, index.trained_count = arrays["centroids"], trained
        ids, vectors, sizes = arrays["ids"], arrays["vectors"], arrays["sizes"]  # each read from the zip once
        bounds = np.cumsum(np.concatenate([[0], sizes]))
        index.list_ids = [ids[a:b] for a, b in zip(bounds[:-1], bounds[1:])]
        index.list_vectors = [vectors[a:b] for a, b in zip(bounds[:-1], bounds[1:])]
        index._where = dict(zip(ids.tolist(), np.repeat(np.arange(len(sizes)), sizes).tolist()))
        return index

    def get_vectors(self, ids) -> tuple[np.ndarray, np.ndarray]:
        """Stored vectors for the ids that are present, as (ids, matrix)."""
        by_list: dict[int, list[int]] = {}
        for i in ids:
            c = self._where.get(int(i))
            if c is not None:
                by_list.setdefault(c, []).append(int(i))
        found, rows = [], []
        for c, wanted in by_list.items():
            mask = np.isin(self.list_ids[c], wanted)
            found.append(self.list_ids[c][mask])
            rows.append(self.list_vectors[c][mask])
        if not found:
            return np.empty(0, dtype=np.int64), np.empty((0, self.dim), dtype=np.float32)
        return np.concatenate(found), np.concatenate(rows)

    def retrain(self) -> None:
        if len(self):
            self.train(np.concatenate(self.list_vectors))

    def nbytes(self) -> int:
        return len(self.to_bytes())
