from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from backend.app.core.config import Settings
from backend.app.core.logging import get_logger
from backend.app.core.utils import ensure_dir
from backend.app.ingestion.chunker import ChunkRecord

logger = get_logger("rag.docstore")


@dataclass
class StoredDoc:
    doc_id: str
    doc_name: str
    source_path: str


@dataclass
class StoredChunk:
    doc_id: str
    doc_name: str
    chunk_id: str
    text: str
    page: Optional[int] = None
    section: Optional[str] = None
    ordinal: int = 0


class DocStore:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        ensure_dir(self.settings.docstore_dir())

        self.docs_path = self.settings.docstore_dir() / "docs.json"
        self.chunks_path = self.settings.docstore_dir() / "chunks.jsonl"

        self._docs: Dict[str, StoredDoc] = {}
        self._chunks: Dict[str, StoredChunk] = {}

        self._load()

    def _load(self) -> None:
        if self.docs_path.exists():
            try:
                docs = json.loads(self.docs_path.read_text(encoding="utf-8"))
                for d in docs:
                    sd = StoredDoc(**d)
                    self._docs[sd.doc_id] = sd
            except Exception:
                logger.exception("docstore.docs_load_failed")

        if self.chunks_path.exists():
            try:
                for line in self.chunks_path.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    sc = StoredChunk(**obj)
                    self._chunks[sc.chunk_id] = sc
            except Exception:
                logger.exception("docstore.chunks_load_failed")

        logger.debug(
            "docstore.loaded",
            extra={"docs": len(self._docs), "chunks": len(self._chunks)},
        )

    def add_doc(self, doc: StoredDoc) -> None:
        self._docs[doc.doc_id] = doc
        self._persist_docs()

    def _persist_docs(self) -> None:
        data = [d.__dict__ for d in self._docs.values()]
        self.docs_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    def add_chunks(self, chunks: List[ChunkRecord]) -> None:
        # append to JSONL
        with self.chunks_path.open("a", encoding="utf-8") as f:
            for c in chunks:
                sc = StoredChunk(
                    doc_id=c.doc_id,
                    doc_name=c.doc_name,
                    chunk_id=c.chunk_id,
                    text=c.text,
                    page=c.page,
                    section=c.section,
                    ordinal=c.ordinal,
                )
                self._chunks[sc.chunk_id] = sc
                f.write(json.dumps(sc.__dict__, ensure_ascii=False) + "\n")

        logger.debug("docstore.chunks_added", extra={"count": len(chunks), "total": len(self._chunks)})

    def get_chunk(self, chunk_id: str) -> Optional[StoredChunk]:
        return self._chunks.get(chunk_id)

    def all_chunks(self) -> List[StoredChunk]:
        return list(self._chunks.values())

    def list_docs(self) -> List[dict]:
        return [d.__dict__ for d in self._docs.values()]

    def count_chunks(self) -> int:
        return len(self._chunks)
