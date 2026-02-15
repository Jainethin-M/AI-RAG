from __future__ import annotations

import json
import logging
import sys
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from backend.app.core.security import mask_secrets

request_id_var: ContextVar[Optional[str]] = ContextVar("request_id", default=None)

_STANDARD_ATTRS = {
    "name",
    "msg",
    "args",
    "levelname",
    "levelno",
    "pathname",
    "filename",
    "module",
    "exc_info",
    "exc_text",
    "stack_info",
    "lineno",
    "funcName",
    "created",
    "msecs",
    "relativeCreated",
    "thread",
    "threadName",
    "processName",
    "process",
    "message",
}


def _json_default(o: Any) -> str:
    if isinstance(o, (datetime,)):
        return o.isoformat()
    if isinstance(o, Path):
        return str(o)
    return str(o)


class RequestIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        rid = getattr(record, "request_id", None) or request_id_var.get()
        if rid:
            setattr(record, "request_id", rid)
        return True


class JsonFormatter(logging.Formatter):
    def __init__(self, debug: bool) -> None:
        super().__init__()
        self.debug = debug

    def format(self, record: logging.LogRecord) -> str:
        base: Dict[str, Any] = {
            "ts": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }

        rid = getattr(record, "request_id", None) or request_id_var.get()
        if rid:
            base["request_id"] = rid

        extras: Dict[str, Any] = {}
        for k, v in record.__dict__.items():
            if k in _STANDARD_ATTRS:
                continue
            extras[k] = v

        extras = mask_secrets(extras)

        if extras:
            base.update(extras)

        if self.debug:
            base["src"] = f"{record.filename}:{record.lineno}"

        return json.dumps(base, default=_json_default, ensure_ascii=False)


def setup_logging(settings) -> None:
    enabled = bool(getattr(settings, "logging_enabled", lambda: False)())
    level = logging.DEBUG if enabled else logging.WARNING

    root = logging.getLogger()
    for h in list(root.handlers):
        root.removeHandler(h)

    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(level)
    handler.setFormatter(JsonFormatter(debug=enabled))
    handler.addFilter(RequestIdFilter())

    root.addHandler(handler)
    root.setLevel(level)

    # Reduce noisy libraries unless DEBUG
    logging.getLogger("uvicorn").setLevel(level)
    logging.getLogger("uvicorn.error").setLevel(level)
    logging.getLogger("uvicorn.access").setLevel(level)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
