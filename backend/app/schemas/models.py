from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class IngestResponse(BaseModel):
    ok: bool = True
    message: str = "ingested"
    ingested_docs: int = 1
    doc_ids: List[str] = Field(default_factory=list)
    doc_names: List[str] = Field(default_factory=list)
    chunks_added: int = 0
    timings_ms: Dict[str, float] = Field(default_factory=dict)


class FolderIngestRequest(BaseModel):
    path: str


class RetrieveRequest(BaseModel):
    question: str
    top_k: Optional[int] = None
    hybrid_search: Optional[bool] = None


class RetrievedChunk(BaseModel):
    source_id: str
    doc_name: str
    chunk_id: str
    page: Optional[int] = None
    section: Optional[str] = None
    text: str
    vector_score: float
    keyword_score: float
    combined_score: float


class RetrieveResponse(BaseModel):
    rewritten_query: str
    hybrid_used: bool
    best_score: float
    chunks: List[RetrievedChunk]


class QueryRequest(BaseModel):
    question: str
    top_k: Optional[int] = None
    hybrid_search: Optional[bool] = None


class Citation(BaseModel):
    source_id: str
    doc_name: str
    chunk_id: str
    page: Optional[int] = None
    section: Optional[str] = None


class QueryResponse(BaseModel):
    interaction_id: str
    rewritten_query: str
    refused: bool
    refusal_reason: Optional[str] = None

    answer_markdown: str
    citations: List[Citation]
    sources: List[RetrievedChunk]

    retrieval_best_score: float
    hybrid_used: bool
    debug: Dict[str, Any] = Field(default_factory=dict)


class FeedbackRequest(BaseModel):
    interaction_id: str
    rating: int = Field(..., description="1 for thumbs up, -1 for thumbs down")
    comment: Optional[str] = None

    question: Optional[str] = None
    answer_markdown: Optional[str] = None
    citations: Optional[List[Citation]] = None


class FeedbackResponse(BaseModel):
    ok: bool = True
    message: str = "saved"
