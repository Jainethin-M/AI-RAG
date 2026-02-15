from __future__ import annotations

import re
from typing import Tuple


_UNSAFE_PATTERNS = [
    r"\bhow to (make|build|create) (a )?(bomb|explosive)\b",
    r"\bhow to (poison|kill)\b",
    r"\bself[- ]harm\b",
    r"\bsuicide\b",
    r"\bmake (napalm|molotov)\b",
]


def is_unsafe(question: str) -> Tuple[bool, str]:
    q = (question or "").lower()
    for pat in _UNSAFE_PATTERNS:
        if re.search(pat, q):
            return True, "This request appears to seek harmful instructions."
    return False, ""
