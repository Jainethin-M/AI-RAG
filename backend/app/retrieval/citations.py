from __future__ import annotations

from typing import List, Optional

from backend.app.schemas.models import Citation


def build_citations(source_chunks: List[dict]) -> List[Citation]:
    citations: List[Citation] = []
    for src in source_chunks:
        citations.append(
            Citation(
                source_id=src["source_id"],
                doc_name=src.get("doc_name", ""),
                chunk_id=src.get("chunk_id", ""),
                page=src.get("page"),
                section=src.get("section"),
            )
        )
    return citations


def format_citations_markdown(citations: List[Citation]) -> str:
    """
    Deterministic formatting used in UI and tests.
    """
    lines = []
    for c in citations:
        parts = [f"**[{c.source_id}]** `{c.doc_name}`", f"chunk `{c.chunk_id}`"]
        if c.page is not None:
            parts.append(f"page {c.page}")
        if c.section:
            parts.append(f"section “{c.section}”")
        lines.append("- " + " — ".join(parts))
    return "\n".join(lines) if lines else "_No citations available._"
