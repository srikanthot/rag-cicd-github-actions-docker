"""HTTP API.

/health  liveness: the process is up (used by the container HEALTHCHECK)
/ready   readiness: the index is reachable and non-empty (used before routing traffic)
/api/chat  grounded answer with citations
"""

from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from ragservice import __version__
from ragservice.config import Settings, get_settings
from ragservice.logging_setup import configure, request_id
from ragservice.rag import RAGService, build
from ragservice.schemas import ChatRequest, ChatResponse, Health

log = logging.getLogger("ragservice.api")


def create_app(settings: Settings | None = None, service: RAGService | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.service = service or build(settings)
        log.info(
            "started",
            extra={"fields": {"version": __version__, "sha": settings.git_sha, "provider": settings.rag_provider}},
        )
        yield

    app = FastAPI(title="RAG service", version=__version__, lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"], allow_headers=["*"])

    @app.middleware("http")
    async def access_log(request: Request, call_next):
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
        token = request_id.set(rid)
        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            log.exception("unhandled error")
            response = JSONResponse({"detail": "internal error", "request_id": rid}, status_code=500)
        response.headers["x-request-id"] = rid
        log.info(
            "request",
            extra={
                "fields": {
                    "method": request.method,
                    "path": request.url.path,
                    "status": response.status_code,
                    "ms": int((time.perf_counter() - started) * 1000),
                }
            },
        )
        request_id.reset(token)
        return response

    @app.get("/health", response_model=Health)
    def health() -> Health:
        return Health(status="ok", version=__version__, git_sha=settings.git_sha, config=settings.public_summary())

    @app.get("/ready")
    def ready(request: Request):
        ok, detail = request.app.state.service.retriever.ready()
        return JSONResponse({"ready": ok, "detail": detail}, status_code=200 if ok else 503)

    @app.post("/api/chat", response_model=ChatResponse)
    async def chat(req: ChatRequest, request: Request) -> ChatResponse:
        return await run_in_threadpool(request.app.state.service.answer, req)

    return app


def app_factory() -> FastAPI:
    """Entry point for uvicorn/gunicorn: ``ragservice.api:app_factory`` with ``--factory``."""
    return create_app()
