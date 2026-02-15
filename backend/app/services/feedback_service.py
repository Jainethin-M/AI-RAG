from __future__ import annotations

import json
from typing import Any, Dict, List

from backend.app.core.config import Settings
from backend.app.core.logging import get_logger
from backend.app.schemas.models import FeedbackRequest, FeedbackResponse
from backend.app.storage.feedback_store import FeedbackStore

logger = get_logger("rag.feedback_service")


class FeedbackService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.store = FeedbackStore(settings=settings)

    def add_feedback(self, payload: FeedbackRequest) -> FeedbackResponse:
        if payload.rating not in (1, -1):
            return FeedbackResponse(ok=False, message="rating must be 1 or -1")

        citations_json = None
        if payload.citations is not None:
            citations_json = json.dumps([c.model_dump() for c in payload.citations], ensure_ascii=False)

        self.store.insert_feedback(
            interaction_id=payload.interaction_id,
            rating=int(payload.rating),
            comment=payload.comment or "",
            question=payload.question or "",
            answer=payload.answer_markdown or "",
            citations_json=citations_json or "",
        )

        logger.debug(
            "feedback.saved",
            extra={
                "interaction_id": payload.interaction_id,
                "rating": payload.rating,
                "has_comment": bool(payload.comment),
            },
        )
        return FeedbackResponse(ok=True, message="saved")

    def export_feedback_jsonl(self) -> str:
        return self.store.export_jsonl()

    def export_feedback_json(self) -> Dict[str, Any]:
        return {"items": self.store.export_json()}
