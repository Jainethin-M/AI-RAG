from __future__ import annotations

import re
from typing import Any, Dict, List

from backend.app.llm.base import BaseLLMProvider

_STOPWORDS = {
    "the", "a", "an", "and", "or", "to", "of", "in", "on", "for", "with", "is", "are", "was", "were",
    "be", "as", "by", "it", "this", "that", "these", "those", "at", "from", "into", "about", "what",
    "when", "where", "who", "why", "how", "can", "could", "should", "would", "do", "does", "did",
}


def _tokenize(text: str) -> List[str]:
    toks = re.findall(r"[a-z0-9]+", (text or "").lower())
    return [t for t in toks if t not in _STOPWORDS and len(t) > 2]


def _split_sentences(text: str) -> List[str]:
    # Basic sentence split; also split by newlines for bullets.
    text = re.sub(r"\s+", " ", (text or "").strip())
    if not text:
        return []
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [p.strip() for p in parts if p.strip()]


class ExtractiveProvider(BaseLLMProvider):
    """
    Runs with zero external dependencies/keys.
    Builds answers from retrieved sentences and appends citations.
    """

    def rewrite_query(self, question: str) -> str:
        q = (question or "").strip()
        q = re.sub(r"^[\s]*(what|when|where|who|why|how)\b[:\s]*", "", q, flags=re.IGNORECASE).strip()
        q = re.sub(r"[^\w\s-]", " ", q)
        q = re.sub(r"\s+", " ", q).strip()
        return q or (question or "")

    def generate_answer(self, question: str, sources: List[Dict[str, Any]]) -> str:
        q_toks = set(_tokenize(question))
        if not sources:
            return "UNSUPPORTED:\nNo sources were retrieved."

        scored: List[Dict[str, Any]] = []
        for src in sources:
            text = src.get("text", "") or ""
            sentences = _split_sentences(text)
            for sent in sentences:
                s_toks = set(_tokenize(sent))
                overlap = len(q_toks.intersection(s_toks))
                if overlap > 0:
                    scored.append({"overlap": overlap, "sentence": sent, "sid": src["source_id"]})

        if not scored:
            # If nothing overlaps, we refuse (guardrail).
            return "UNSUPPORTED:\nThe retrieved sources do not contain information that matches your question."

        scored.sort(key=lambda x: x["overlap"], reverse=True)

        # Take top sentences across sources; avoid duplicates
        used = set()
        selected = []
        for item in scored:
            sent = item["sentence"]
            key = sent.lower()
            if key in used:
                continue
            used.add(key)
            selected.append(item)
            if len(selected) >= 5:
                break

        lines = []
        lines.append("Here’s what I found in your documents:")
        for it in selected:
            # Always end the statement with citation(s)
            lines.append(f"- {it['sentence']} [{it['sid']}]")

        return "\n".join(lines)
