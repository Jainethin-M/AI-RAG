from __future__ import annotations

import time
from pathlib import Path
from typing import List
from uuid import uuid4

from backend.app.core.config import Settings
from backend.app.core.logging import get_logger
from backend.app.ingestion.ingest import ingest_to_chunks
from backend.app.schemas.models import IngestResponse
from backend.app.storage.doc_store import DocStore, StoredDoc

logger = get_logger("rag.ingest_service")


class IngestService:
    def __init__(self, settings: Settings, doc_store: DocStore, embedder, vector_store, keyword_index) -> None:
        self.settings = settings
        self.doc_store = doc_store
        self.embedder = embedder
        self.vector_store = vector_store
        self.keyword_index = keyword_index

    def ingest_file(self, file_path: Path) -> IngestResponse:
        t0 = time.perf_counter()
        doc_id = str(uuid4())

        artifacts = ingest_to_chunks(
            doc_id=doc_id,
            file_path=file_path,
            chunk_size=self.settings.CHUNK_SIZE,
            chunk_overlap=self.settings.CHUNK_OVERLAP,
        )

        # Persist doc + chunks
        doc = StoredDoc(doc_id=doc_id, doc_name=artifacts.doc_name, source_path=str(file_path))
        self.doc_store.add_doc(doc)
        self.doc_store.add_chunks(artifacts.chunks)

        # Embed
        t1 = time.perf_counter()
        texts = [c.text for c in artifacts.chunks]
        embs = self.embedder.embed_texts(texts)
        embed_ms = (time.perf_counter() - t1) * 1000.0

        # Vector store
        t2 = time.perf_counter()
        self.vector_store.add(embs, [c.chunk_id for c in artifacts.chunks])
        vec_ms = (time.perf_counter() - t2) * 1000.0

        # Keyword index rebuild (simple, laptop-friendly)
        t3 = time.perf_counter()
        self.keyword_index.rebuild(self.doc_store)
        kw_ms = (time.perf_counter() - t3) * 1000.0

        total_ms = (time.perf_counter() - t0) * 1000.0

        logger.debug(
            "ingest.file_complete",
            extra={
                "doc_id": doc_id,
                "doc_name": artifacts.doc_name,
                "chunks": len(artifacts.chunks),
                "parse_ms": round(artifacts.parse_ms, 2),
                "chunk_ms": round(artifacts.chunk_ms, 2),
                "embed_ms": round(embed_ms, 2),
                "vector_add_ms": round(vec_ms, 2),
                "keyword_rebuild_ms": round(kw_ms, 2),
                "total_ms": round(total_ms, 2),
            },
        )

        return IngestResponse(
            ok=True,
            message="ingested",
            ingested_docs=1,
            doc_ids=[doc_id],
            doc_names=[artifacts.doc_name],
            chunks_added=len(artifacts.chunks),
            timings_ms={
                "parse_ms": round(artifacts.parse_ms, 2),
                "chunk_ms": round(artifacts.chunk_ms, 2),
                "embed_ms": round(embed_ms, 2),
                "vector_add_ms": round(vec_ms, 2),
                "keyword_rebuild_ms": round(kw_ms, 2),
                "total_ms": round(total_ms, 2),
            },
        )

    def ingest_folder(self, folder: Path) -> IngestResponse:
        supported = []
        for p in sorted(folder.rglob("*")):
            if p.is_file() and p.suffix.lower() in {".pdf", ".html", ".htm", ".md", ".markdown"}:
                supported.append(p)

        if not supported:
            return IngestResponse(ok=False, message=f"No supported docs found in {folder}", ingested_docs=0)

        doc_ids: List[str] = []
        doc_names: List[str] = []
        total_chunks = 0
        total_timings = {"total_ms": 0.0}

        t0 = time.perf_counter()
        for p in supported:
            r = self.ingest_file(p)
            doc_ids.extend(r.doc_ids)
            doc_names.extend(r.doc_names)
            total_chunks += r.chunks_added

        total_timings["total_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

        return IngestResponse(
            ok=True,
            message=f"ingested {len(supported)} documents from folder",
            ingested_docs=len(supported),
            doc_ids=doc_ids,
            doc_names=doc_names,
            chunks_added=total_chunks,
            timings_ms=total_timings,
        )
