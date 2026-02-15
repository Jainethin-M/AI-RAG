from __future__ import annotations

import time
from uuid import uuid4

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

from backend.app.core.logging import get_logger, request_id_var

logger = get_logger("rag.http")


class RequestIdMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        rid = request.headers.get("X-Request-ID") or str(uuid4())
        token = request_id_var.set(rid)

        start = time.perf_counter()
        logger.debug(
            "http.request_start",
            extra={
                "method": request.method,
                "path": request.url.path,
                "query": str(request.url.query),
            },
        )

        try:
            response: Response = await call_next(request)
        except Exception:
            logger.exception(
                "http.request_error",
                extra={"method": request.method, "path": request.url.path},
            )
            raise
        finally:
            duration_ms = (time.perf_counter() - start) * 1000.0
            # response may not exist if exception; keep log minimal
            logger.debug(
                "http.request_end",
                extra={
                    "method": request.method,
                    "path": request.url.path,
                    "duration_ms": round(duration_ms, 2),
                },
            )
            request_id_var.reset(token)

        response.headers["X-Request-ID"] = rid
        return response
