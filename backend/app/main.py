from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.api.routes import router as api_router
from backend.app.core.config import get_settings
from backend.app.core.container import build_container
from backend.app.core.logging import get_logger, setup_logging
from backend.app.core.middleware import RequestIdMiddleware


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    setup_logging(settings)
    logger = get_logger("rag.app")
    logger.info("app.startup", extra={"app": settings.APP_NAME, "vector_store": settings.VECTOR_STORE})

    container = build_container(settings)
    app.state.container = container

    yield

    logger.info("app.shutdown")


def create_app() -> FastAPI:
    settings = get_settings()

    app = FastAPI(
        title=settings.APP_NAME,
        version="1.0.0",
        lifespan=lifespan,
        docs_url="/swagger",     # Swagger UI moved here
        redoc_url=None,          # optional
        openapi_url="/openapi.json",
    )


    # Streamlit uses server-side requests (no browser CORS), but enabling CORS is harmless for local dev.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.add_middleware(RequestIdMiddleware)

    app.include_router(api_router)
    return app


app = create_app()
