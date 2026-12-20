import numpy as np
import pytest

from storage.object_store import ObjectStore
from vector.embed import HashEmbedder, MiniLMEmbedder, model_cached
from vector.segments import SegmentStore


def test_hash_embedder_deterministic_and_normalized():
    embedder = HashEmbedder(dim=64)
    first = embedder.embed(["waterproof tent", "kitchen knife"])
    assert first.shape == (2, 64) and first.dtype == np.float32
    assert np.allclose(np.linalg.norm(first, axis=1), 1.0)
    assert np.array_equal(first, HashEmbedder(dim=64).embed(["waterproof tent", "kitchen knife"]))
    assert embedder.manifest["dimension"] == 64


def test_hash_embedder_shared_words_score_higher():
    a, b, c = HashEmbedder().embed(["waterproof rain jacket", "waterproof tent", "stainless kettle"])
    assert a @ b > a @ c


def test_segment_roundtrip(tmp_path):
    store = SegmentStore(ObjectStore(tmp_path / "objects"))
    vectors = np.random.default_rng(1).normal(size=(5, 8)).astype(np.float32)
    segment = store.write([3, 1, 4, 1_000_000, 5], vectors)
    ids, back = store.read(segment)
    assert ids.tolist() == [3, 1, 4, 1_000_000, 5]
    assert np.array_equal(back, vectors)


@pytest.mark.skipif(not model_cached(), reason="all-MiniLM-L6-v2 not downloaded")
def test_minilm_manifest():
    embedder = MiniLMEmbedder()
    assert embedder.manifest["model_id"] == "sentence-transformers/all-MiniLM-L6-v2"
    assert embedder.manifest["dimension"] == 384
    assert len(embedder.manifest["revision"]) == 40  # a git commit hash, not "unknown"
    vectors = embedder.embed(["a waterproof tent"])
    assert vectors.shape == (1, 384) and abs(np.linalg.norm(vectors[0]) - 1) < 1e-5
