from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List


class BaseLLMProvider(ABC):
    """
    LLM interface used for:
    - query rewriting
    - answer generation

    Providers MUST support strict citation formatting requirements.
    """

    @abstractmethod
    def rewrite_query(self, question: str) -> str:
        raise NotImplementedError

    @abstractmethod
    def generate_answer(self, question: str, sources: List[Dict[str, Any]]) -> str:
        raise NotImplementedError
