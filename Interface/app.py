# Interface/app.py
from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Literal, Optional

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field, field_validator

import utils
from config import get_config
from Interface.rag_service import rag_service

_CFG = get_config()
logger = utils.get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    utils.setup_headless_logging()
    logger.info("Starting up FastAPI application...")
    rag_service.initialize()
    yield
    logger.info("Shutting down FastAPI application...")


app = FastAPI(title="Agentic Legal RAG", lifespan=lifespan)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
app.mount("/static", StaticFiles(directory=os.path.join(BASE_DIR, "static")), name="static")
templates = Jinja2Templates(directory=os.path.join(BASE_DIR, "templates"))

TemplateName = Literal["default_qa", "chain_of_thought_legal", "summarize_statute", "compare_clauses"]


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=_CFG["MAX_QUERY_CHARS"])
    top_k: Optional[int] = Field(default=None, ge=1, le=_CFG["MAX_TOP_K"])
    template_name: TemplateName = "default_qa"
    hybrid: bool = False
    rerank: bool = False

    @field_validator("query")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("query must not be blank")
        return v


@app.get("/", response_class=HTMLResponse)
async def get_ui(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")


# Plain `def`: FastAPI runs it in a worker thread, so a long agent run does not
# block the event loop (and /health stays responsive).
@app.post("/chat")
def chat_endpoint(request: ChatRequest):
    if not rag_service.is_ready:
        raise HTTPException(status_code=503, detail="Service is still loading models.")
    try:
        return rag_service.chat(
            query=request.query,
            top_k=request.top_k,
            template_name=request.template_name,
            hybrid=request.hybrid,
            rerank=request.rerank,
        )
    except (RuntimeError, ValueError, KeyError) as exc:
        logger.exception("Chat request failed: %s", exc)
        raise HTTPException(status_code=500, detail="Internal error while answering the question.") from exc


@app.get("/health")
async def health_check():
    return {
        "status": "ok",
        "ready": rag_service.is_ready,
        "llm_provider": rag_service.provider_name or None,
        "indexed_chunks": rag_service.collection_size,
    }


if __name__ == "__main__":
    uvicorn.run("Interface.app:app", host=_CFG["HOST"], port=_CFG["PORT"], reload=False)
