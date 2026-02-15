from __future__ import annotations

import os
import time
from typing import Any, Dict, Optional

import requests
from dotenv import load_dotenv

from backend.app.core.logging import get_logger, setup_logging
from backend.app.core.config import Settings

load_dotenv(override=False)

# Reuse backend-style structured logging for UI
_ui_settings = Settings.from_env()
setup_logging(_ui_settings)
logger = get_logger("rag.ui")


def backend_url_default() -> str:
    return os.getenv("BACKEND_URL", "http://localhost:8000").rstrip("/")


def post_json(url: str, payload: Dict[str, Any], timeout_s: int = 120) -> Dict[str, Any]:
    t0 = time.perf_counter()
    r = requests.post(url, json=payload, timeout=timeout_s)
    dt = (time.perf_counter() - t0) * 1000.0
    logger.debug("ui.http_post", extra={"url": url, "status": r.status_code, "ms": round(dt, 2)})
    r.raise_for_status()
    return r.json()


def post_file(url: str, file_bytes: bytes, filename: str, timeout_s: int = 300) -> Dict[str, Any]:
    t0 = time.perf_counter()
    files = {"file": (filename, file_bytes)}
    r = requests.post(url, files=files, timeout=timeout_s)
    dt = (time.perf_counter() - t0) * 1000.0
    logger.debug("ui.http_upload", extra={"url": url, "status": r.status_code, "ms": round(dt, 2), "filename": filename, "bytes": len(file_bytes)})
    r.raise_for_status()
    return r.json()


def get_text(url: str, timeout_s: int = 120) -> str:
    r = requests.get(url, timeout=timeout_s)
    r.raise_for_status()
    return r.text
