"""Embedding pipeline. MiniLMEmbedder is the disclosed pretrained model; HashEmbedder is for tests."""

import hashlib
from pathlib import Path
import re

import numpy as np

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"


def model_cached() -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache
        return isinstance(try_to_load_from_cache(MODEL_ID, "config.json"), str)
    except Exception:
        return False


class HashEmbedder:
    """Deterministic bag-of-words hashing, so tests need no model download. Not semantic."""

    def __init__(self, dim: int = 256):
        self.dim = dim
        self.manifest = {"model_id": "hash-bag-of-words", "revision": "1", "dimension": dim,
                         "source": "vector/embed.py (test only)"}

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in re.findall(r"[a-z0-9]+", text.lower()):
                out[row, int.from_bytes(hashlib.blake2b(word.encode(), digest_size=4).digest(), "little") % self.dim] += 1
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)


class MiniLMEmbedder:
    """sentence-transformers/all-MiniLM-L6-v2: 384-dim, mean pooling, L2-normalized."""

    def __init__(self, batch_size: int = 64):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(MODEL_ID, device="cpu")
        self.batch_size = batch_size
        from huggingface_hub import try_to_load_from_cache
        config_path = try_to_load_from_cache(MODEL_ID, "config.json")  # .../snapshots/<commit>/config.json
        self.manifest = {"model_id": MODEL_ID,
                         "revision": Path(config_path).parent.name if isinstance(config_path, str) else "unknown",
                         "dimension": getattr(self.model, "get_embedding_dimension",
                                              self.model.get_sentence_embedding_dimension)(),
                         "source": "https://huggingface.co/" + MODEL_ID}

    def embed(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(list(texts), batch_size=self.batch_size, normalize_embeddings=True,
                                 convert_to_numpy=True, show_progress_bar=False).astype(np.float32)
