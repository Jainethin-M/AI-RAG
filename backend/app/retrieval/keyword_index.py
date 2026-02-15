from __future__ import annotations

import pickle
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

from rank_bm25 import BM25Okapi

from backend.app.core.config import Settings
from backend.app.core.logging import get_logger
from backend.app.core.utils import ensure_dir
from backend.app.storage.doc_store import DocStore

logger = get_logger("rag.keyword")

_STOPWORDS = {
    "the", "a", "an", "and", "or", "to", "of", "in", "on", "for", "with", "is", "are", "was", "were",
    "be", "as", "by", "it", "this", "that", "these", "those", "at", "from", "into", "about", "what",
    "when", "where", "who", "why", "how", "can", "could", "should", "would", "do", "does", "did",
}


def tokenize(text: str) -> List[str]:
    toks = re.findall(r"[a-z0-9]+", (text or "").lower())
    return [t for t in toks if t not in _STOPWORDS and len(t) > 2]


@dataclass
class KeywordIndex:
    settings: Settings
    bm25: BM25Okapi | None = None
    chunk_ids: List[str] | None = None
    corpus_tokens: List[List[str]] | None = None

    def _path(self) -> Path:
        ensure_dir(self.settings.keyword_dir())
        return self.settings.keyword_dir() / "bm25.pkl"

    def load_or_build(self, doc_store: DocStore) -> None:
        p = self._path()
        if p.exists():
            try:
                with p.open("rb") as f:
                    data = pickle.load(f)
                self.bm25 = data["bm25"]
                self.chunk_ids = data["chunk_ids"]
                self.corpus_tokens = data["corpus_tokens"]
                logger.debug("keyword.load_ok", extra={"chunks": len(self.chunk_ids or [])})
                return
            except Exception:
                logger.exception("keyword.load_failed_rebuilding")

        self.rebuild(doc_store)

    def rebuild(self, doc_store: DocStore) -> None:
        chunks = doc_store.all_chunks()
        chunk_ids = [c.chunk_id for c in chunks]
        corpus = [tokenize(c.text) for c in chunks]

        if corpus:
            bm25 = BM25Okapi(corpus)
        else:
            bm25 = None

        self.bm25 = bm25
        self.chunk_ids = chunk_ids
        self.corpus_tokens = corpus

        p = self._path()
        with p.open("wb") as f:
            pickle.dump({"bm25": bm25, "chunk_ids": chunk_ids, "corpus_tokens": corpus}, f)

        logger.debug("keyword.rebuild_complete", extra={"chunks": len(chunk_ids)})

    def search(self, query: str, top_n: int) -> List[Tuple[str, float]]:
        if not self.bm25 or not self.chunk_ids:
            return []
        q_tokens = tokenize(query)
        if not q_tokens:
            return []
        scores = self.bm25.get_scores(q_tokens)
        # get top_n indices
        idxs = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_n]
        out: List[Tuple[str, float]] = []
        for i in idxs:
            out.append((self.chunk_ids[i], float(scores[i])))
        return out
