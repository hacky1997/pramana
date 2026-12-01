# Interface/app.py
import os
import uvicorn
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

import utils
from Interface.rag_service import rag_service

@asynccontextmanager
async def lifespan(app: FastAPI):
    # 1. Hijack all prints and route them strictly to server.log
    utils.setup_headless_logging()
    logger = utils.get_logger(__name__)
    logger.info("Starting up FastAPI application...")
    
    # 2. Load models, database, and compile the Agentic Graph
    rag_service.initialize()
    
    yield
    
    logger.info("Shutting down FastAPI application...")

app = FastAPI(title="Agentic Legal RAG", lifespan=lifespan)

# Resolve paths dynamically so it works no matter where you run the script from
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Make sure these folders exist to avoid FastAPI startup crashes
os.makedirs(os.path.join(BASE_DIR, "static"), exist_ok=True)
os.makedirs(os.path.join(BASE_DIR, "templates"), exist_ok=True)

app.mount("/static", StaticFiles(directory=os.path.join(BASE_DIR, "static")), name="static")
templates = Jinja2Templates(directory=os.path.join(BASE_DIR, "templates"))

# Define the expected JSON payload for the chat endpoint
class ChatRequest(BaseModel):
    query: str
    top_k: int = 5
    template_name: str = "default_qa"
    hybrid: bool = False
    rerank: bool = False

@app.get("/", response_class=HTMLResponse)
async def get_ui(request: Request):
    """Serves the main HTML interface."""
    return templates.TemplateResponse(request=request, name="index.html")

@app.post("/chat")
async def chat_endpoint(request: ChatRequest):
    """Receives UI requests, invokes the RAG agent, and returns JSON."""
    result = rag_service.chat(
        query=request.query,
        top_k=request.top_k,
        template_name=request.template_name,
        hybrid=request.hybrid,
        rerank=request.rerank
    )
    return result

@app.get("/health")
async def health_check():
    """Quick endpoint to verify the server and models are fully loaded."""
    return {"status": "ok", "ready": rag_service.is_ready}

if __name__ == "__main__":
    # Provides a clean startup path
    uvicorn.run("Interface.app:app", host="127.0.0.1", port=8080, reload=False)