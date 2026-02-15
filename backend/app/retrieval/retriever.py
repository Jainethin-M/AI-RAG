from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

from backend.app.core.config import Settings
from backend.app.core.logging import get_logger
from backend.app.llm.base import BaseLLMProvider
from backend.app.retrieval.query_rewrite import rewrite_query
from backend.app.storage.doc_store import DocStore, StoredChunk

logger = get_logger("rag.retriever")


@dataclass
class Retrieved:
    chunk: StoredChunk
    source_id: str
    vector_score: float
    keyword_score: float
    combined_score: float


@dataclass
class RetrievalOutput:
    rewritten_query: str
    results: List[Retrieved]
    best_score: float
    used_hybrid: bool


def _minmax_norm(vals: List[float]) -> List[float]:
    if not vals:
        return []
    mn = min(vals)
    mx = max(vals)
    if mx - mn < 1e-9:
        return [0.0 for _ in vals]
    return [(v - mn) / (mx - mn) for v in vals]


class Retriever:
    def __init__(
        self,
        settings: Settings,
        embedder,
        vector_store,
        keyword_index,
        doc_store: DocStore,
        llm_provider: BaseLLMProvider,
    ) -> None:
        self.settings = settings
        self.embedder = embedder
        self.vector_store = vector_store
        self.keyword_index = keyword_index
        self.doc_store = doc_store
        self.llm_provider = llm_provider

    def retrieve(self, question: str, top_k: int | None = None, hybrid_override: bool | None = None) -> RetrievalOutput:
        top_k = int(top_k or self.settings.TOP_K)
        used_hybrid = self.settings.hybrid_enabled() if hybrid_override is None else bool(hybrid_override)

        rewritten = rewrite_query(self.settings, self.llm_provider, question)

        # Embed query
        q_emb = self.embedder.embed_query(rewritten)

        # Oversample candidates for reranking
        candidate_n = max(top_k * 4, top_k)

        vec_hits: List[Tuple[str, float]] = self.vector_store.search(q_emb, top_n=candidate_n)
        kw_hits: List[Tuple[str, float]] = self.keyword_index.search(rewritten, top_n=candidate_n) if used_hybrid else []

        logger.debug(
            "retrieval.raw_hits",
            extra={
                "question": question,
                "rewritten": rewritten,
                "top_k": top_k,
                "candidate_n": candidate_n,
                "vec_hits": len(vec_hits),
                "kw_hits": len(kw_hits),
                "hybrid": used_hybrid,
            },
        )

        # Merge candidates
        cand: Dict[str, Dict[str, float]] = {}
        for cid, s in vec_hits:
            cand.setdefault(cid, {})["vector"] = float(s)
        for cid, s in kw_hits:
            cand.setdefault(cid, {})["keyword"] = float(s)

        if not cand:
            return RetrievalOutput(rewritten_query=rewritten, results=[], best_score=0.0, used_hybrid=used_hybrid)

        cids = list(cand.keys())
        vec_scores = [cand[c].get("vector", 0.0) for c in cids]
        kw_scores = [cand[c].get("keyword", 0.0) for c in cids]

        vec_norm = _minmax_norm(vec_scores)
        kw_norm = _minmax_norm(kw_scores)

        wv = float(self.settings.HYBRID_VECTOR_WEIGHT)
        wk = float(self.settings.HYBRID_KEYWORD_WEIGHT)
        # Normalize weights if both set oddly
        wsum = wv + wk
        if wsum <= 0:
            wv, wk = 1.0, 0.0
            wsum = 1.0
        wv /= wsum
        wk /= wsum

        combined = []
        for i, cid in enumerate(cids):
            comb = (wv * vec_norm[i]) + (wk * kw_norm[i]) if used_hybrid else vec_norm[i]
            combined.append((cid, comb, vec_scores[i], kw_scores[i]))

        combined.sort(key=lambda x: x[1], reverse=True)
        top = combined[:top_k]

        results: List[Retrieved] = []
        for idx, (cid, comb, vraw, kraw) in enumerate(top):
            chunk = self.doc_store.get_chunk(cid)
            if not chunk:
                # should not happen; skip
                continue
            sid = f"S{idx+1}"
            results.append(
                Retrieved(
                    chunk=chunk,
                    source_id=sid,
                    vector_score=float(vraw),
                    keyword_score=float(kraw),
                    combined_score=float(comb),
                )
            )

        best_score = float(results[0].combined_score) if results else 0.0

        logger.debug(
            "retrieval.rerank_complete",
            extra={
                "hybrid": used_hybrid,
                "top_k": top_k,
                "best_score": round(best_score, 4),
                "candidates_preview": [
                    {
                        "chunk_id": r.chunk.chunk_id,
                        "combined": round(r.combined_score, 4),
                        "vector": round(r.vector_score, 4),
                        "keyword": round(r.keyword_score, 4),
                    }
                    for r in results[: min(5, len(results))]
                ],
            },
        )

        return RetrievalOutput(rewritten_query=rewritten, results=results, best_score=best_score, used_hybrid=used_hybrid)
