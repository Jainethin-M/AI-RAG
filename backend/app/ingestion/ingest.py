from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import List

from backend.app.core.logging import get_logger
from backend.app.ingestion.chunker import ChunkRecord, chunk_blocks
from backend.app.ingestion.parsers import parse_file

logger = get_logger("rag.ingest")


@dataclass
class IngestArtifacts:
    doc_id: str
    doc_name: str
    file_path: Path
    chunks: List[ChunkRecord]
    parse_ms: float
    chunk_ms: float


def ingest_to_chunks(doc_id: str, file_path: Path, chunk_size: int, chunk_overlap: int) -> IngestArtifacts:
    doc_name = file_path.name

    t0 = time.perf_counter()
    blocks = parse_file(file_path)
    parse_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    chunks = chunk_blocks(
        doc_id=doc_id,
        doc_name=doc_name,
        blocks=blocks,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunk_ms = (time.perf_counter() - t1) * 1000.0

    logger.debug(
        "ingest.to_chunks_complete",
        extra={"doc_id": doc_id, "doc_name": doc_name, "parse_ms": round(parse_ms, 2), "chunk_ms": round(chunk_ms, 2), "chunks": len(chunks)},
    )

    return IngestArtifacts(
        doc_id=doc_id,
        doc_name=doc_name,
        file_path=file_path,
        chunks=chunks,
        parse_ms=parse_ms,
        chunk_ms=chunk_ms,
    )
