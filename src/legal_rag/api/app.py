"""HTTP API + web UI."""

from __future__ import annotations

import re
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from legal_rag.api.admin import UPLOAD_PATH
from legal_rag.api.admin import router as admin_router
from legal_rag.api.auth import principal
from legal_rag.api.bodylimit import BodyLimitMiddleware
from legal_rag.api.ratelimit import TokenBucket
from legal_rag.api.schemas import ChatRequest, ChatResponse, ChunkOut
from legal_rag.api.service import rag_service
from legal_rag.llm.providers import available_providers
from legal_rag.obs import metrics, tracing
from legal_rag.obs.logging import bind_request, configure_logging, get_logger, warn_removed_settings
from legal_rag.settings import get_settings

_S = get_settings()
logger = get_logger(__name__)
BASE_DIR = Path(__file__).resolve().parent
_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{8,64}$")

limiter = TokenBucket(_S.rate_limit_per_min, _S.rate_limit_burst)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    configure_logging(_S.log_level, _S.log_format, _S.log_file)
    warn_removed_settings()
    tracing.setup(_S)
    logger.info("starting", extra={"auth_mode": _S.auth_mode})
    rag_service.initialize()
    yield
    logger.info("shutting down")
    tracing.shutdown()


app = FastAPI(title="Agentic Legal RAG", version="0.2.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
templates = Jinja2Templates(directory=BASE_DIR / "templates")

if _S.cors_origins.strip():
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[o.strip() for o in _S.cors_origins.split(",") if o.strip()],
        allow_methods=["GET", "POST"],
        allow_headers=["Authorization", "Content-Type", "X-API-Key", "X-Request-ID"],
    )

# Added before request_context, so it runs inside it: a 413 still gets the request id and headers.
app.add_middleware(BodyLimitMiddleware, max_bytes=_S.max_body_bytes, path_limits={UPLOAD_PATH: _S.max_upload_bytes})
app.include_router(admin_router)


@app.middleware("http")
async def request_context(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
    incoming = request.headers.get("x-request-id", "")
    request_id = incoming if _REQUEST_ID_RE.match(incoming) else uuid.uuid4().hex
    request.state.request_id = request_id

    with bind_request(request_id=request_id, route=request.url.path):
        response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; script-src 'self' https://cdn.jsdelivr.net; "
        "style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; img-src 'self' data:; connect-src 'self'"
    )
    return response


def caller(request: Request) -> str:
    """Auth (if enabled) + rate limit. Returns the caller's principal id."""
    who = principal(request)
    limiter.check(who)
    return who


def _ready() -> None:
    if not rag_service.is_ready:
        raise HTTPException(status_code=503, detail="Service is still loading models.")


def _check_provider(body: ChatRequest) -> None:
    if body.llm_provider is not None and body.llm_provider not in available_providers(_S):
        raise HTTPException(status_code=422, detail=f"LLM provider {body.llm_provider!r} has no API key configured.")


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def ui(request: Request) -> Response:
    return templates.TemplateResponse(request=request, name="index.html", context={"auth": _S.auth_mode != "none"})


# Plain `def`: FastAPI runs it in a worker thread, so a long agent run never blocks the event loop.
@app.post("/chat", response_model=ChatResponse)
def chat(body: ChatRequest, request: Request, who: str = Depends(caller)) -> dict[str, object]:
    _ready()
    _check_provider(body)
    try:
        return rag_service.chat(body, who, request.state.request_id)
    except (RuntimeError, ValueError, KeyError) as exc:
        logger.exception("chat failed")
        raise HTTPException(status_code=500, detail="Internal error while answering the question.") from exc


@app.post("/chat/stream")
def chat_stream(body: ChatRequest, request: Request, who: str = Depends(caller)) -> StreamingResponse:
    """Same as /chat, as server-sent events: meta, step*, token*, reset?, then final | error."""
    _ready()
    _check_provider(body)
    return StreamingResponse(
        rag_service.stream(body, who, request.state.request_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/chunks/{chunk_id}", response_model=ChunkOut)
def get_chunk(chunk_id: str, who: str = Depends(caller)) -> dict[str, object]:
    _ready()
    if not re.fullmatch(r"[A-Za-z0-9:_./-]{1,200}", chunk_id):
        raise HTTPException(status_code=400, detail="Invalid chunk id")
    chunk = rag_service.get_chunk(chunk_id)
    if chunk is None:
        raise HTTPException(status_code=404, detail="Chunk not found")
    return chunk


@app.get("/health", include_in_schema=False)
async def health() -> dict[str, str]:
    """Liveness: the process is up."""
    return {"status": "ok"}


@app.get("/ready", include_in_schema=False)
async def ready() -> JSONResponse:
    """Readiness: models loaded, index present, which LLM backend is active."""
    body = {
        "ready": rag_service.is_ready,
        "llm_provider": rag_service.provider_name or None,
        "llm_providers": available_providers(_S),  # the ones a request may choose (ChatRequest.llm_provider)
        "embedding_model": rag_service.embedding_model or None,
        "index": rag_service.index_name or None,
        "indexed_chunks": rag_service.collection_size,
        "auth_mode": _S.auth_mode,
    }
    return JSONResponse(body, status_code=200 if rag_service.is_ready else 503)


@app.get("/metrics", include_in_schema=False)
def metrics_endpoint(request: Request) -> Response:
    if not _S.metrics_public:
        principal(request)
    return Response(metrics.render(), media_type="text/plain; version=0.0.4")
