from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from fastapi.responses import PlainTextResponse

from backend.app.core.logging import get_logger
from backend.app.core.utils import ensure_dir, is_supported_doc_extension, secure_filename
from backend.app.schemas.models import (
    FeedbackRequest,
    FeedbackResponse,
    FolderIngestRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
    RetrieveRequest,
    RetrieveResponse,
)

router = APIRouter()
logger = get_logger("rag.api")


@router.get("/health")
def health() -> dict:
    return {"status": "ok"}


@router.get("/docs")
def list_docs(request: Request) -> dict:
    container = request.app.state.container
    docs = container.doc_store.list_docs()
    return {"docs": docs, "count": len(docs)}


@router.post("/ingest/upload", response_model=IngestResponse)
async def ingest_upload(request: Request, file: UploadFile = File(...)) -> IngestResponse:
    container = request.app.state.container
    settings = container.settings

    filename = secure_filename(file.filename or "upload")
    ext = Path(filename).suffix.lower()
    if not is_supported_doc_extension(ext):
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {ext}")

    ensure_dir(settings.upload_dir())

    dest_path = settings.upload_dir() / f"{os.urandom(4).hex()}_{filename}"
    content = await file.read()
    dest_path.write_bytes(content)

    logger.debug(
        "ingest.upload_received",
        extra={
            "file_name": file.filename,
            "saved_to": str(dest_path),
            "bytes": len(content),
        },
    )

    result = container.ingest_service.ingest_file(dest_path)
    return result


@router.post("/ingest/folder", response_model=IngestResponse)
def ingest_folder(request: Request, payload: FolderIngestRequest) -> IngestResponse:
    container = request.app.state.container
    folder = Path(payload.path).expanduser().resolve()

    if not folder.exists() or not folder.is_dir():
        raise HTTPException(status_code=400, detail=f"Folder not found: {folder}")

    # This is a laptop-friendly demo: we allow ingesting any local folder path.
    # If you want to sandbox it, restrict to project root.
    result = container.ingest_service.ingest_folder(folder)
    return result


@router.post("/retrieve", response_model=RetrieveResponse)
def retrieve(request: Request, payload: RetrieveRequest) -> RetrieveResponse:
    container = request.app.state.container
    return container.rag_service.retrieve_only(payload)


@router.post("/query", response_model=QueryResponse)
def query(request: Request, payload: QueryRequest) -> QueryResponse:
    container = request.app.state.container
    return container.rag_service.answer(payload)


@router.post("/feedback", response_model=FeedbackResponse)
def feedback(request: Request, payload: FeedbackRequest) -> FeedbackResponse:
    container = request.app.state.container
    return container.feedback_service.add_feedback(payload)


@router.get("/feedback/export")
def export_feedback(request: Request, format: Optional[str] = "jsonl"):
    container = request.app.state.container
    format = (format or "jsonl").lower().strip()

    if format not in {"jsonl", "json"}:
        raise HTTPException(status_code=400, detail="format must be 'jsonl' or 'json'")

    if format == "jsonl":
        text = container.feedback_service.export_feedback_jsonl()
        return PlainTextResponse(text, media_type="text/plain")
    return container.feedback_service.export_feedback_json()
