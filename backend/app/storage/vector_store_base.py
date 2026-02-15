from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Tuple

import numpy as np


class VectorStore(ABC):
    @abstractmethod
    def add(self, embeddings: np.ndarray, chunk_ids: List[str]) -> None:
        raise NotImplementedError

    @abstractmethod
    def search(self, query_embedding: np.ndarray, top_n: int) -> List[Tuple[str, float]]:
        raise NotImplementedError
    