from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from backend.app.core.logging import get_logger
from backend.app.ingestion.parsers import TextBlock

logger = get_logger("rag.chunker")


@dataclass
class ChunkRecord:
    doc_id: str
    doc_name: str
    chunk_id: str
    text: str
    page: Optional[int] = None
    section: Optional[str] = None
    ordinal: int = 0


def chunk_blocks(
    doc_id: str,
    doc_name: str,
    blocks: List[TextBlock],
    chunk_size: int,
    chunk_overlap: int,
) -> List[ChunkRecord]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap must be >= 0")
    if chunk_overlap >= chunk_size:
        # Avoid infinite loops; degrade overlap.
        chunk_overlap = max(0, chunk_size // 4)

    chunks: List[ChunkRecord] = []
    ordinal = 0

    for block in blocks:
        words = block.text.split()
        if not words:
            continue

        start = 0
        while start < len(words):
            end = min(start + chunk_size, len(words))
            chunk_words = words[start:end]
            if not chunk_words:
                break

            chunk_text = " ".join(chunk_words).strip()
            chunk_id = f"{doc_id}:{ordinal:06d}"
            chunks.append(
                ChunkRecord(
                    doc_id=doc_id,
                    doc_name=doc_name,
                    chunk_id=chunk_id,
                    text=chunk_text,
                    page=block.page,
                    section=block.section,
                    ordinal=ordinal,
                )
            )
            ordinal += 1

            if end >= len(words):
                break
            start = max(0, end - chunk_overlap)

    logger.debug(
        "chunker.complete",
        extra={
            "doc_name": doc_name,
            "blocks": len(blocks),
            "chunks": len(chunks),
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
        },
    )
    return chunks
