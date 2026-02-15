from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

import requests

from backend.app.core.logging import get_logger
from backend.app.llm.base import BaseLLMProvider

logger = get_logger("rag.llm")


class OpenAICompatibleProvider(BaseLLMProvider):
    """
    Works with:
    - OpenAI: base_url=https://api.openai.com/v1, api_key required
    - Local OpenAI-compatible servers: base_url=http://localhost:1234/v1 (api_key often optional)
    """

    def __init__(
        self,
        base_url: str,
        api_key: Optional[str],
        model: str,
        temperature: float = 0.2,
        timeout_s: int = 60,
    ) -> None:
        self.base_url = (base_url or "").rstrip("/")
        self.api_key = api_key
        self.model = model
        self.temperature = float(temperature)
        self.timeout_s = int(timeout_s)

    def _headers(self) -> Dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _chat(self, messages: List[Dict[str, str]], temperature: Optional[float] = None) -> str:
        url = f"{self.base_url}/chat/completions"
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature if temperature is None else float(temperature),
        }

        logger.debug("llm.chat_request", extra={"base_url": self.base_url, "model": self.model, "messages": len(messages)})

        resp = requests.post(url, headers=self._headers(), data=json.dumps(payload), timeout=self.timeout_s)
        if resp.status_code >= 400:
            logger.error("llm.chat_error", extra={"status_code": resp.status_code, "body": resp.text[:500]})
            raise RuntimeError(f"LLM request failed: {resp.status_code}: {resp.text[:200]}")

        data = resp.json()
        return data["choices"][0]["message"]["content"]

    def rewrite_query(self, question: str) -> str:
        system = (
            "Rewrite the user's question into a short search query optimized for document retrieval. "
            "Return ONLY the rewritten query as plain text. Do not add quotes."
        )
        user = f"Question: {question}"
        out = self._chat(
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0.0,
        )
        return (out or "").strip()

    def generate_answer(self, question: str, sources: List[Dict[str, Any]]) -> str:
        # We require strict behavior: answer only from sources OR UNSUPPORTED.
        system = (
            "You are a retrieval-grounded assistant.\n"
            "RULES:\n"
            "1) You MUST answer ONLY using information in SOURCES.\n"
            "2) If SOURCES do not contain enough information to answer, respond EXACTLY with:\n"
            "   UNSUPPORTED:\n"
            "   <one short sentence explaining the missing info>\n"
            "3) If you answer, EVERY sentence MUST end with citations in square brackets using ONLY the source ids, "
            "like [S1] or [S1][S2].\n"
            "4) Do not invent sources. Do not cite anything outside SOURCES.\n"
            "5) Keep the answer concise and factual.\n"
        )

        formatted_sources = []
        for src in sources:
            meta = []
            meta.append(f"doc={src.get('doc_name')}")
            meta.append(f"chunk={src.get('chunk_id')}")
            if src.get("page"):
                meta.append(f"page={src.get('page')}")
            if src.get("section"):
                meta.append(f"section={src.get('section')}")
            meta_str = ", ".join(meta)
            formatted_sources.append(
                f"{src['source_id']} ({meta_str}):\n{src.get('text','')}"
            )

        user = (
            f"Question:\n{question}\n\n"
            f"SOURCES:\n" + "\n\n".join(formatted_sources)
        )

        out = self._chat(
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=self.temperature,
        )
        return (out or "").strip()
