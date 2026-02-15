from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer

from backend.app.core.config import Settings
from backend.app.core.logging import get_logger

logger = get_logger("rag.embedder")


class BaseEmbedder:
    def dim(self) -> int:
        raise NotImplementedError

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        raise NotImplementedError

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_texts([text])[0]


@dataclass
class SentenceTransformerEmbedder(BaseEmbedder):
    model_name: str
    _model: SentenceTransformer

    @classmethod
    def create(cls, model_name: str) -> "SentenceTransformerEmbedder":
        logger.debug("embedder.load_model_start", extra={"model": model_name})
        model = SentenceTransformer(model_name)
        logger.debug("embedder.load_model_complete", extra={"model": model_name, "dim": model.get_sentence_embedding_dimension()})
        return cls(model_name=model_name, _model=model)

    def dim(self) -> int:
        return int(self._model.get_sentence_embedding_dimension())

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        # normalize_embeddings=True => cosine similarity via inner product
        embs = self._model.encode(
            texts,
            batch_size=32,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return np.asarray(embs, dtype=np.float32)


@dataclass
class HashEmbedder(BaseEmbedder):
    dimension: int = 384

    def dim(self) -> int:
        return int(self.dimension)

    def _seed_from_text(self, text: str) -> int:
        h = hashlib.sha256((text or "").encode("utf-8", errors="ignore")).digest()
        return int.from_bytes(h[:8], "big", signed=False)

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for i, t in enumerate(texts):
            seed = self._seed_from_text(t)
            rng = np.random.default_rng(seed)
            v = rng.normal(size=self.dimension).astype(np.float32)
            # normalize
            n = np.linalg.norm(v) + 1e-12
            out[i] = v / n
        return out


def make_embedder(settings: Settings) -> BaseEmbedder:
    kind = (settings.EMBEDDING_PROVIDER or "sentence_transformers").strip().lower()
    if kind == "hash":
        logger.debug("embedder.using_hash", extra={"dim": 384})
        return HashEmbedder(dimension=384)
    # default
    return SentenceTransformerEmbedder.create(settings.EMBEDDING_MODEL)
