from __future__ import annotations

import json
from pathlib import Path
from typing import List, Tuple

import faiss
import numpy as np

from backend.app.core.config import Settings
from backend.app.core.logging import get_logger
from backend.app.core.utils import ensure_dir
from backend.app.storage.vector_store_base import VectorStore

logger = get_logger("rag.faiss")


class FaissVectorStore(VectorStore):
    """
    Cosine similarity via inner product on normalized embeddings.
    Stores:
      - FAISS index on disk
      - id_map list mapping FAISS row -> chunk_id
    """

    def __init__(self, settings: Settings, dim: int) -> None:
        self.settings = settings
        self.dim = int(dim)
        ensure_dir(self.settings.faiss_dir())
        self.index_path = self.settings.faiss_dir() / "index.faiss"
        self.map_path = self.settings.faiss_dir() / "id_map.json"

        self.index = self._load_or_create_index()
        self.id_map: List[str] = self._load_id_map()

    def _load_or_create_index(self):
        if self.index_path.exists():
            idx = faiss.read_index(str(self.index_path))
            if idx.d != self.dim:
                raise ValueError(f"FAISS dim mismatch: index has {idx.d}, embedder has {self.dim}")
            logger.debug("faiss.loaded", extra={"path": str(self.index_path), "dim": self.dim, "ntotal": idx.ntotal})
            return idx

        # IndexFlatIP for cosine similarity (assuming normalized vectors)
        idx = faiss.IndexFlatIP(self.dim)
        faiss.write_index(idx, str(self.index_path))
        logger.debug("faiss.created", extra={"path": str(self.index_path), "dim": self.dim})
        return idx

    def _load_id_map(self) -> List[str]:
        if self.map_path.exists():
            try:
                return json.loads(self.map_path.read_text(encoding="utf-8"))
            except Exception:
                logger.exception("faiss.id_map_load_failed")
        return []

    def _persist(self) -> None:
        faiss.write_index(self.index, str(self.index_path))
        self.map_path.write_text(json.dumps(self.id_map, ensure_ascii=False, indent=2), encoding="utf-8")

    def add(self, embeddings: np.ndarray, chunk_ids: List[str]) -> None:
        if len(chunk_ids) == 0:
            return
        embs = np.asarray(embeddings, dtype=np.float32)
        if embs.ndim != 2 or embs.shape[1] != self.dim:
            raise ValueError(f"Embeddings shape mismatch: got {embs.shape}, expected (*, {self.dim})")

        # assume normalized embeddings (SentenceTransformer uses normalize_embeddings=True)
        self.index.add(embs)
        self.id_map.extend(chunk_ids)
        self._persist()

        logger.debug("faiss.add_complete", extra={"added": len(chunk_ids), "ntotal": self.index.ntotal})

    def search(self, query_embedding: np.ndarray, top_n: int) -> List[Tuple[str, float]]:
        if self.index.ntotal == 0:
            return []
        q = np.asarray(query_embedding, dtype=np.float32).reshape(1, -1)
        if q.shape[1] != self.dim:
            raise ValueError(f"Query embedding dim mismatch: got {q.shape[1]}, expected {self.dim}")

        scores, idxs = self.index.search(q, int(top_n))
        out: List[Tuple[str, float]] = []
        for score, idx in zip(scores[0].tolist(), idxs[0].tolist()):
            if idx < 0 or idx >= len(self.id_map):
                continue
            out.append((self.id_map[idx], float(score)))
        return out
