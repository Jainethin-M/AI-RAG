from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List

from backend.app.core.config import Settings
from backend.app.core.logging import get_logger
from backend.app.core.utils import ensure_dir

logger = get_logger("rag.feedback_store")


@dataclass
class FeedbackRow:
    interaction_id: str
    rating: int
    comment: str
    question: str
    answer: str
    citations_json: str
    created_at: str


class FeedbackStore:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        ensure_dir(self.settings.feedback_dir())
        self.db_path = self.settings.feedback_dir() / "feedback.db"
        self._init_db()

    def _connect(self):
        return sqlite3.connect(str(self.db_path))

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    interaction_id TEXT,
                    rating INTEGER,
                    comment TEXT,
                    question TEXT,
                    answer TEXT,
                    citations_json TEXT,
                    created_at TEXT DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
                );
                """
            )
        logger.debug("feedback.db_ready", extra={"path": str(self.db_path)})

    def insert_feedback(self, interaction_id: str, rating: int, comment: str, question: str, answer: str, citations_json: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO feedback (interaction_id, rating, comment, question, answer, citations_json) VALUES (?, ?, ?, ?, ?, ?);",
                (interaction_id, rating, comment, question, answer, citations_json),
            )

    def export_json(self) -> List[dict]:
        with self._connect() as conn:
            cur = conn.execute(
                "SELECT interaction_id, rating, comment, question, answer, citations_json, created_at FROM feedback ORDER BY id ASC;"
            )
            rows = cur.fetchall()

        out = []
        for r in rows:
            out.append(
                {
                    "interaction_id": r[0],
                    "rating": r[1],
                    "comment": r[2],
                    "question": r[3],
                    "answer": r[4],
                    "citations": json.loads(r[5]) if r[5] else [],
                    "created_at": r[6],
                }
            )
        return out

    def export_jsonl(self) -> str:
        items = self.export_json()
        return "\n".join(json.dumps(it, ensure_ascii=False) for it in items) + ("\n" if items else "")
