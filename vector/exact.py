"""Brute-force top-k by inner product (cosine on normalized vectors): the ground truth."""

import numpy as np


def top_k(scores: np.ndarray, ids: np.ndarray, k: int) -> list[tuple[int, float]]:
    """Best k by score descending, ties broken by smaller id."""
    order = np.lexsort((ids, -scores))[:k]
    return [(int(ids[i]), float(scores[i])) for i in order]


def exact_top_k(matrix: np.ndarray, ids: np.ndarray, query: np.ndarray, k: int) -> list[tuple[int, float]]:
    if len(ids) == 0:
        return []
    return top_k(matrix @ np.asarray(query, dtype=np.float32), np.asarray(ids), k)
