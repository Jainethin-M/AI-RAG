from __future__ import annotations

import re

from backend.app.core.config import Settings
from backend.app.core.logging import get_logger
from backend.app.llm.base import BaseLLMProvider

logger = get_logger("rag.rewrite")


def heuristic_rewrite(question: str) -> str:
    q = (question or "").strip()
    q = re.sub(r"^[\s]*(what|when|where|who|why|how)\b[:\s]*", "", q, flags=re.IGNORECASE).strip()
    q = re.sub(r"[^\w\s-]", " ", q)
    q = re.sub(r"\s+", " ", q).strip()
    return q or (question or "")


def rewrite_query(settings: Settings, llm_provider: BaseLLMProvider, question: str) -> str:
    if not settings.query_rewrite_enabled():
        return question

    # If provider is extractive, it still has rewrite_query implemented.
    try:
        rewritten = (llm_provider.rewrite_query(question) or "").strip()
        rewritten = rewritten if rewritten else heuristic_rewrite(question)
        logger.debug("rewrite.complete", extra={"original": question, "rewritten": rewritten})
        return rewritten
    except Exception:
        logger.exception("rewrite.failed_falling_back")
        return heuristic_rewrite(question)
