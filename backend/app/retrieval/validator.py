from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Set, Tuple


_CIT_RE = re.compile(r"\[(S\d+)\]")


def extract_source_ids(answer_markdown: str) -> List[str]:
    return _CIT_RE.findall(answer_markdown or "")


def split_statements(markdown_text: str) -> List[str]:
    """
    "Statement" = sentence-like unit or bullet line.
    We split on:
      - newline
      - sentence-ending punctuation followed by whitespace
    """
    text = (markdown_text or "").strip()
    if not text:
        return []

    # remove fenced code blocks to avoid false negatives
    text = re.sub(r"```.*?```", "", text, flags=re.DOTALL)

    parts = re.split(r"\n+|(?<=[.!?])\s+", text)
    statements = [p.strip() for p in parts if p and p.strip()]
    return statements


@dataclass
class ValidationResult:
    ok: bool
    reason: str
    citation_coverage: float
    unknown_citations: List[str]


def validate_answer_strict(answer_markdown: str, valid_source_ids: Set[str], require_coverage: float = 1.0) -> ValidationResult:
    cited = extract_source_ids(answer_markdown)
    cited_set = set(cited)

    unknown = sorted(list(cited_set.difference(valid_source_ids)))

    statements = split_statements(answer_markdown)
    if not statements:
        return ValidationResult(ok=False, reason="Empty answer.", citation_coverage=0.0, unknown_citations=unknown)

    with_cit = 0
    for s in statements:
        if _CIT_RE.search(s):
            with_cit += 1

    coverage = with_cit / max(1, len(statements))

    if unknown:
        return ValidationResult(
            ok=False,
            reason=f"Answer used unknown citations: {unknown}",
            citation_coverage=coverage,
            unknown_citations=unknown,
        )

    if coverage + 1e-9 < require_coverage:
        return ValidationResult(
            ok=False,
            reason=f"Citation coverage too low: {coverage:.2f} < {require_coverage:.2f}",
            citation_coverage=coverage,
            unknown_citations=[],
        )

    # Also require at least one citation somewhere
    if not cited:
        return ValidationResult(ok=False, reason="No citations found in answer.", citation_coverage=coverage, unknown_citations=[])

    return ValidationResult(ok=True, reason="OK", citation_coverage=coverage, unknown_citations=[])
