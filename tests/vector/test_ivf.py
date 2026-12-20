import numpy as np
import pytest

from vector.exact import exact_top_k
from vector.ivf import IVFIndex


def _normalize(matrix):
    return (matrix / np.linalg.norm(matrix, axis=1, keepdims=True)).astype(np.float32)


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(302)
    centers = rng.normal(size=(40, 32))
    vectors = centers[rng.integers(0, 40, 5000)] + 0.3 * rng.normal(size=(5000, 32))
    return np.arange(5000), _normalize(vectors), _normalize(centers[rng.integers(0, 40, 50)]
                                                             + 0.3 * rng.normal(size=(50, 32)))


@pytest.fixture(scope="module")
def index(data):
    ids, vectors, _ = data
    ivf = IVFIndex(32, nlist=64, nprobe=8)
    ivf.train(vectors)
    ivf.add(ids, vectors)
    return ivf


def test_exact_top_k_orders_by_score():
    matrix = _normalize(np.array([[1, 0], [0, 1], [1, 1]], dtype=float))
    hits = exact_top_k(matrix, np.array([10, 11, 12]), np.array([1.0, 0.0]), 2)
    assert [i for i, _ in hits] == [10, 12]
    assert hits[0][1] == pytest.approx(1.0)


def test_recall_at_10_above_0_9(data, index):
    ids, vectors, queries = data
    recalls = []
    for query in queries:
        truth = {i for i, _ in exact_top_k(vectors, ids, query, 10)}
        found = {i for i, _ in index.search(query, 10)}
        recalls.append(len(truth & found) / 10)
    assert np.mean(recalls) >= 0.9


def test_add_remove(data):
    ids, vectors, queries = data
    ivf = IVFIndex(32, nlist=16, nprobe=16)
    ivf.train(vectors[:1000])
    ivf.add(ids[:1000], vectors[:1000])
    top = ivf.search(queries[0], 1)[0][0]
    ivf.remove([top])
    assert top not in {i for i, _ in ivf.search(queries[0], 50)}
    assert len(ivf) == 999


def test_update_is_remove_add(data):
    ids, vectors, queries = data
    ivf = IVFIndex(32, nlist=16, nprobe=16)
    ivf.train(vectors[:500])
    ivf.add(ids[:500], vectors[:500])
    ivf.remove([7])
    ivf.add([7], queries[:1])
    assert ivf.search(queries[0], 1)[0][0] == 7
    assert len(ivf) == 500


def test_roundtrip_bytes(data, index):
    _, _, queries = data
    copy = IVFIndex.from_bytes(index.to_bytes())
    assert copy.search(queries[1], 10) == index.search(queries[1], 10)
    assert len(copy) == len(index)


def test_allowed_filter(data, index):
    _, _, queries = data
    allowed = set(range(0, 5000, 7))
    hits = index.search(queries[2], 10, nprobe=64, allowed=allowed)
    assert hits and all(i in allowed for i, _ in hits)


def test_needs_retrain(data):
    ids, vectors, _ = data
    ivf = IVFIndex(32, nlist=8)
    ivf.train(vectors[:100])
    ivf.add(ids[:150], vectors[:150])
    assert not ivf.needs_retrain
    ivf.add(ids[150:200], vectors[150:200])
    assert ivf.needs_retrain


def test_k_larger_than_index(data):
    ids, vectors, queries = data
    ivf = IVFIndex(32, nlist=4, nprobe=4)
    ivf.train(vectors[:5])
    ivf.add(ids[:5], vectors[:5])
    assert len(ivf.search(queries[0], 50)) == 5


def test_empty_index_search_returns_empty():
    assert IVFIndex(4).search(np.ones(4, dtype=np.float32), 3) == []
