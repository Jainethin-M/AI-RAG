from __future__ import annotations

from typing import List, Tuple

import numpy as np
import psycopg2
from pgvector.psycopg2 import register_vector

from backend.app.core.config import Settings
from backend.app.core.logging import get_logger
from backend.app.storage.vector_store_base import VectorStore

logger = get_logger("rag.pgvector")


class PgVectorStore(VectorStore):
    """
    Optional vector store using Postgres + pgvector.

    Requires:
      VECTOR_STORE=pgvector
      PGVECTOR_DATABASE_URL=postgresql://...

    Stores embeddings in table `rag_embeddings` keyed by chunk_id.
    """

    def __init__(self, settings: Settings, dim: int) -> None:
        self.settings = settings
        self.dim = int(dim)
        dsn = (settings.PGVECTOR_DATABASE_URL or "").strip()
        if not dsn:
            raise ValueError("PGVECTOR_DATABASE_URL is required when VECTOR_STORE=pgvector")

        self.conn = psycopg2.connect(dsn)
        register_vector(self.conn)
        self.conn.autocommit = True
        self._ensure_schema()

    def _ensure_schema(self) -> None:
        with self.conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS rag_embeddings (
                    chunk_id TEXT PRIMARY KEY,
                    embedding vector({self.dim})
                );
                """
            )
        logger.debug("pgvector.schema_ready", extra={"dim": self.dim})

    def add(self, embeddings: np.ndarray, chunk_ids: List[str]) -> None:
        if not chunk_ids:
            return
        embs = np.asarray(embeddings, dtype=np.float32)
        if embs.ndim != 2 or embs.shape[1] != self.dim:
            raise ValueError(f"Embeddings shape mismatch: got {embs.shape}, expected (*, {self.dim})")

        with self.conn.cursor() as cur:
            for cid, emb in zip(chunk_ids, embs):
                cur.execute(
                    "INSERT INTO rag_embeddings (chunk_id, embedding) VALUES (%s, %s) "
                    "ON CONFLICT (chunk_id) DO NOTHING;",
                    (cid, emb.tolist()),
                )
        logger.debug("pgvector.add_complete", extra={"added": len(chunk_ids)})

    def search(self, query_embedding: np.ndarray, top_n: int) -> List[Tuple[str, float]]:
        q = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
        if q.shape[0] != self.dim:
            raise ValueError(f"Query embedding dim mismatch: got {q.shape[0]}, expected {self.dim}")

        with self.conn.cursor() as cur:
            # <=> is cosine distance; similarity = 1 - distance
            cur.execute(
                "SELECT chunk_id, 1 - (embedding <=> %s) AS score "
                "FROM rag_embeddings "
                "ORDER BY embedding <=> %s "
                "LIMIT %s;",
                (q.tolist(), q.tolist(), int(top_n)),
            )
            rows = cur.fetchall()

        return [(r[0], float(r[1])) for r in rows]
