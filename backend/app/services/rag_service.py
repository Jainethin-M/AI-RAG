from __future__ import annotations

from typing import Any, Dict, List
from uuid import uuid4

from backend.app.core.config import Settings
from backend.app.core.logging import get_logger
from backend.app.retrieval.citations import build_citations
from backend.app.retrieval.safety import is_unsafe
from backend.app.retrieval.validator import validate_answer_strict
from backend.app.schemas.models import QueryRequest, QueryResponse, RetrieveRequest, RetrieveResponse, RetrievedChunk
from backend.app.storage.doc_store import DocStore
from backend.app.llm.base import BaseLLMProvider

logger = get_logger("rag.rag_service")


class RagService:
    def __init__(self, settings: Settings, retriever, llm_provider: BaseLLMProvider, doc_store: DocStore) -> None:
        self.settings = settings
        self.retriever = retriever
        self.llm_provider = llm_provider
        self.doc_store = doc_store

    def _refusal(self, interaction_id: str, rewritten_query: str, reason: str, sources: List[dict], best_score: float, hybrid_used: bool, debug: Dict[str, Any]) -> QueryResponse:
        citations = build_citations(sources)
        # Always provide a clear refusal template
        answer = (
            "I can’t answer that from your uploaded documents.\n\n"
            f"**Reason:** {reason}\n"
        )
        if sources:
            answer += "\n**Retrieved evidence (insufficient):**\n"
            for s in sources:
                line = f"- [{s['source_id']}] `{s['doc_name']}` — chunk `{s['chunk_id']}`"
                if s.get("page"):
                    line += f" (page {s['page']})"
                if s.get("section"):
                    line += f" — section “{s['section']}”"
                answer += line + "\n"
        else:
            answer += "\n**Retrieved evidence:** none (no documents ingested or empty index)\n"

        return QueryResponse(
            interaction_id=interaction_id,
            rewritten_query=rewritten_query,
            refused=True,
            refusal_reason=reason,
            answer_markdown=answer.strip(),
            citations=citations,
            sources=[RetrievedChunk(**s) for s in sources],
            retrieval_best_score=best_score,
            hybrid_used=hybrid_used,
            debug=debug
        )


    def _extractive_fallback(self, sources: List[dict], max_points: int = 3) -> str:
        """Return an extractive, fully-cited answer from the retrieved sources.

        Used when the LLM is overly conservative (e.g., returns `UNSUPPORTED:`)
        but retrieval indicates we have sufficient evidence.
        """

        if not sources:
            return "I can’t answer that from your uploaded documents."

        ranked = sorted(sources, key=lambda s: float(s.get("combined_score", 0.0)), reverse=True)
        ranked = [s for s in ranked if (s.get("text") or "").strip()][:max_points]

        if not ranked:
            sid = sources[0].get("source_id", "S1")
            return f"I can’t answer that from your uploaded documents. [{sid}]"

        first_id = ranked[0]["source_id"]
        lines: List[str] = [f"Relevant excerpts from your documents [{first_id}]", ""]
        for s in ranked:
            txt = (s.get("text") or "").strip()
            if not txt:
                continue
            lines.append(f"- {txt} [{s['source_id']}]")

        return "\n".join(lines).strip()

    def retrieve_only(self, payload: RetrieveRequest) -> RetrieveResponse:
        out = self.retriever.retrieve(payload.question, top_k=payload.top_k, hybrid_override=payload.hybrid_search)
        chunks = []
        for r in out.results:
            chunks.append(
                RetrievedChunk(
                    source_id=r.source_id,
                    doc_name=r.chunk.doc_name,
                    chunk_id=r.chunk.chunk_id,
                    page=r.chunk.page,
                    section=r.chunk.section,
                    text=r.chunk.text,
                    vector_score=r.vector_score,
                    keyword_score=r.keyword_score,
                    combined_score=r.combined_score,
                )
            )
        return RetrieveResponse(
            rewritten_query=out.rewritten_query,
            hybrid_used=out.used_hybrid,
            best_score=out.best_score,
            chunks=chunks,
        )

    def answer(self, payload: QueryRequest) -> QueryResponse:
        interaction_id = str(uuid4())
        question = payload.question

        unsafe, unsafe_reason = is_unsafe(question)
        if unsafe:
            logger.warning("guardrail.unsafe", extra={"interaction_id": interaction_id, "reason": unsafe_reason})
            return self._refusal(
                interaction_id=interaction_id,
                rewritten_query=question,
                reason=unsafe_reason,
                sources=[],
                best_score=0.0,
                hybrid_used=bool(payload.hybrid_search) if payload.hybrid_search is not None else self.settings.hybrid_enabled(),
                debug={"guardrail": "unsafe"},
            )

        if self.doc_store.count_chunks() == 0:
            logger.warning("guardrail.no_docs", extra={"interaction_id": interaction_id})
            return self._refusal(
                interaction_id=interaction_id,
                rewritten_query=question,
                reason="No documents have been ingested yet. Upload documents first.",
                sources=[],
                best_score=0.0,
                hybrid_used=bool(payload.hybrid_search) if payload.hybrid_search is not None else self.settings.hybrid_enabled(),
                debug={"guardrail": "no_docs"},
            )

        out = self.retriever.retrieve(question, top_k=payload.top_k, hybrid_override=payload.hybrid_search)

        # Build sources payload for LLM + response
        sources: List[dict] = []
        for r in out.results:
            sources.append(
                {
                    "source_id": r.source_id,
                    "doc_name": r.chunk.doc_name,
                    "chunk_id": r.chunk.chunk_id,
                    "page": r.chunk.page,
                    "section": r.chunk.section,
                    "text": r.chunk.text,
                    "vector_score": r.vector_score,
                    "keyword_score": r.keyword_score,
                    "combined_score": r.combined_score,
                }
            )

        debug: Dict[str, Any] = {
            "retrieval_best_score": out.best_score,
            "hybrid_used": out.used_hybrid,
            "top_k": payload.top_k or self.settings.TOP_K,
            "min_chunks": self.settings.MIN_CHUNKS,
            "min_retrieval_score": self.settings.MIN_RETRIEVAL_SCORE,
        }

        # Guardrails: not enough evidence
        if len(sources) < int(self.settings.MIN_CHUNKS):
            reason = f"Not enough retrieved chunks ({len(sources)} < {self.settings.MIN_CHUNKS})."
            logger.warning("guardrail.too_few_chunks", extra={"interaction_id": interaction_id, "reason": reason})
            return self._refusal(
                interaction_id=interaction_id,
                rewritten_query=out.rewritten_query,
                reason=reason,
                sources=sources,
                best_score=out.best_score,
                hybrid_used=out.used_hybrid,
                debug={**debug, "guardrail": "too_few_chunks"},
            )

        if float(out.best_score) < float(self.settings.MIN_RETRIEVAL_SCORE):
            reason = f"Retrieval confidence too low (best_score={out.best_score:.3f} < {self.settings.MIN_RETRIEVAL_SCORE})."
            logger.warning("guardrail.low_confidence", extra={"interaction_id": interaction_id, "reason": reason})
            return self._refusal(
                interaction_id=interaction_id,
                rewritten_query=out.rewritten_query,
                reason=reason,
                sources=sources,
                best_score=out.best_score,
                hybrid_used=out.used_hybrid,
                debug={**debug, "guardrail": "low_confidence"},
            )

        # Generate answer (LLM or extractive)
        raw_answer = self.llm_provider.generate_answer(question, sources)

        if raw_answer.startswith("UNSUPPORTED:"):
            # If retrieval is strong enough, fall back to an extractive answer rather than refusing.
            if sources and float(out.best_score) >= float(self.settings.MIN_RETRIEVAL_SCORE):
                logger.warning(
                    "guardrail.unsupported_by_llm_fallback_extractive",
                    extra={"interaction_id": interaction_id, "best_score": out.best_score},
                )
                raw_answer = self._extractive_fallback(sources)
            else:
                reason = raw_answer.split(":", 1)[1].strip() if ":" in raw_answer else "Sources did not support an answer."
                logger.warning("guardrail.unsupported_by_llm", extra={"interaction_id": interaction_id, "reason": reason})
                return self._refusal(
                    interaction_id=interaction_id,
                    rewritten_query=out.rewritten_query,
                    reason=reason,
                    sources=sources,
                    best_score=out.best_score,
                    hybrid_used=out.used_hybrid,
                    debug={**debug, "guardrail": "unsupported"},
                )

        # Strict citation validation: every statement must have citations, and citations must be valid
        valid_ids = {s["source_id"] for s in sources}
        require_cov = float(getattr(self.settings, "CITATION_COVERAGE_MIN", 1.0))
        val = validate_answer_strict(raw_answer, valid_source_ids=valid_ids, require_coverage=require_cov)
        if not val.ok:
            logger.warning(
                "guardrail.citation_validation_failed",
                extra={
                    "interaction_id": interaction_id,
                    "reason": val.reason,
                    "coverage": val.citation_coverage,
                    "unknown_citations": val.unknown_citations,
                },
            )
            return self._refusal(
                interaction_id=interaction_id,
                rewritten_query=out.rewritten_query,
                reason=f"Answer did not meet citation requirements: {val.reason}",
                sources=sources,
                best_score=out.best_score,
                hybrid_used=out.used_hybrid,
                debug={**debug, "guardrail": "citation_validation_failed", "coverage": val.citation_coverage},
            )

        citations = build_citations(sources)

        return QueryResponse(
            interaction_id=interaction_id,
            rewritten_query=out.rewritten_query,
            refused=False,
            refusal_reason=None,
            answer_markdown=raw_answer,
            citations=citations,
            sources=[RetrievedChunk(**s) for s in sources],
            retrieval_best_score=out.best_score,
            hybrid_used=out.used_hybrid,
            debug=debug,
        )
