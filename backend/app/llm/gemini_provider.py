from __future__ import annotations

from typing import Any, Dict, List

from google import genai

from backend.app.core.logging import get_logger
from backend.app.llm.base import BaseLLMProvider

logger = get_logger("rag.llm.gemini")


class GeminiProvider(BaseLLMProvider):
    """
    Gemini Developer API via google-genai SDK.
    Enforces the same strict citation rules via prompting as the OpenAI-compatible provider.
    """

    def __init__(self, api_key: str, model: str = "gemini-2.0-flash", temperature: float = 0.2) -> None:
        if not api_key:
            raise ValueError("GEMINI_API_KEY is required when LLM_PROVIDER=gemini")
        self.client = genai.Client(api_key=api_key)
        self.model = model
        self.temperature = float(temperature)

    def rewrite_query(self, question: str) -> str:
        prompt = (
            "Rewrite the user's question into a short search query optimized for document retrieval.\n"
            "Return ONLY the rewritten query as plain text. Do not add quotes.\n\n"
            f"Question: {question}"
        )
        resp = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config={"temperature": 0.0},
        )
        out = (resp.text or "").strip()
        logger.debug("gemini.rewrite_complete", extra={"model": self.model, "rewritten_len": len(out)})
        return out

    def generate_answer(self, question: str, sources: List[Dict[str, Any]]) -> str:
        system_rules = (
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
            meta = [f"doc={src.get('doc_name')}", f"chunk={src.get('chunk_id')}"]
            if src.get("page"):
                meta.append(f"page={src.get('page')}")
            if src.get("section"):
                meta.append(f"section={src.get('section')}")
            formatted_sources.append(f"{src['source_id']} ({', '.join(meta)}):\n{src.get('text','')}")

        user_prompt = (
            f"{system_rules}\n"
            f"Question:\n{question}\n\n"
            f"SOURCES:\n" + "\n\n".join(formatted_sources)
        )

        resp = self.client.models.generate_content(
            model=self.model,
            contents=user_prompt,
            config={"temperature": self.temperature},
        )
        out = (resp.text or "").strip()
        logger.debug("gemini.answer_generated", extra={"model": self.model, "chars": len(out), "sources": len(sources)})
        return out
