from __future__ import annotations

from dataclasses import dataclass

from backend.app.core.config import Settings
from backend.app.core.logging import get_logger
from backend.app.retrieval.embedder import make_embedder
from backend.app.retrieval.keyword_index import KeywordIndex
from backend.app.retrieval.retriever import Retriever
from backend.app.services.feedback_service import FeedbackService
from backend.app.services.ingest_service import IngestService
from backend.app.services.rag_service import RagService
from backend.app.storage.doc_store import DocStore
from backend.app.storage.faiss_store import FaissVectorStore
from backend.app.storage.pgvector_store import PgVectorStore
from backend.app.llm.extractive_provider import ExtractiveProvider
from backend.app.llm.openai_compatible_provider import OpenAICompatibleProvider
from backend.app.llm.gemini_provider import GeminiProvider



@dataclass
class Container:
    settings: Settings
    doc_store: DocStore
    embedder: object
    vector_store: object
    keyword_index: KeywordIndex
    retriever: Retriever
    ingest_service: IngestService
    rag_service: RagService
    feedback_service: FeedbackService


def _make_vector_store(settings: Settings, dim: int):
    kind = settings.vector_store_kind()
    if kind == "faiss":
        return FaissVectorStore(settings=settings, dim=dim)
    if kind == "pgvector":
        return PgVectorStore(settings=settings, dim=dim)
    raise ValueError(f"Unknown VECTOR_STORE: {settings.VECTOR_STORE}")


def _make_llm_provider(settings: Settings):
    kind = settings.llm_provider_kind()
    if kind == "extractive":
        return ExtractiveProvider()
    if kind == "openai":
        if not settings.LLM_API_KEY:
            raise ValueError("LLM_PROVIDER=openai but LLM_API_KEY is empty")
        return OpenAICompatibleProvider(
            base_url=settings.LLM_BASE_URL,
            api_key=settings.LLM_API_KEY,
            model=settings.LLM_MODEL,
            temperature=settings.LLM_TEMPERATURE,
        )
    if kind == "gemini":
        if not settings.GEMINI_API_KEY:
            raise ValueError("LLM_PROVIDER=gemini but GEMINI_API_KEY is empty")
        return GeminiProvider(
            api_key=settings.GEMINI_API_KEY,
            model=settings.GEMINI_MODEL,
            temperature=settings.LLM_TEMPERATURE,
        )

    if kind == "local":
        # local OpenAI-compatible server (LM Studio, vLLM, etc.)
        return OpenAICompatibleProvider(
            base_url=settings.LOCAL_LLM_BASE_URL,
            api_key=settings.LLM_API_KEY or None,  # often unused for local
            model=settings.LLM_MODEL,
            temperature=settings.LLM_TEMPERATURE,
        )
    raise ValueError(f"Unknown LLM_PROVIDER: {settings.LLM_PROVIDER}")


def build_container(settings: Settings) -> Container:
    logger = get_logger("rag.container")
    logger.debug("container.build_start", extra={"settings": settings.safe_for_logging()})

    doc_store = DocStore(settings=settings)
    embedder = make_embedder(settings=settings)
    dim = embedder.dim()

    vector_store = _make_vector_store(settings=settings, dim=dim)

    keyword_index = KeywordIndex(settings=settings)
    keyword_index.load_or_build(doc_store)

    retriever = Retriever(
        settings=settings,
        embedder=embedder,
        vector_store=vector_store,
        keyword_index=keyword_index,
        doc_store=doc_store,
        llm_provider=_make_llm_provider(settings=settings),
    )

    ingest_service = IngestService(
        settings=settings,
        doc_store=doc_store,
        embedder=embedder,
        vector_store=vector_store,
        keyword_index=keyword_index,
    )

    rag_service = RagService(
        settings=settings,
        retriever=retriever,
        llm_provider=_make_llm_provider(settings=settings),
        doc_store=doc_store,
    )

    feedback_service = FeedbackService(settings=settings)

    logger.debug(
        "container.build_complete",
        extra={
            "doc_count": len(doc_store.list_docs()),
            "chunk_count": doc_store.count_chunks(),
            "vector_store": settings.VECTOR_STORE,
            "embedding_dim": dim,
        },
    )

    return Container(
        settings=settings,
        doc_store=doc_store,
        embedder=embedder,
        vector_store=vector_store,
        keyword_index=keyword_index,
        retriever=retriever,
        ingest_service=ingest_service,
        rag_service=rag_service,
        feedback_service=feedback_service,
    )
