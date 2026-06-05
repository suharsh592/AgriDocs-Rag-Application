"""
FastAPI application — entry point for the API server.

Run with:
    uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

Routes:
    GET  /health   — liveness + DB check
    POST /ask      — RAG Q&A with citations
"""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from .ask import answer_question
from .db import check_db_health
from .models import AskRequest, AskResponse, HealthResponse

# Structured logging to stdout — readable by Docker, Render, etc.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
)
logger = logging.getLogger("agridocs")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup / shutdown hooks (replaces deprecated @app.on_event)."""
    logger.info("AgriDocs API starting …")
    yield
    logger.info("AgriDocs API stopped.")


app = FastAPI(
    title="AgriDocs",
    description="RAG Q&A over agronomy PDFs — answers with citations",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS: allow all origins in development; restrict to your frontend URL in prod.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
)


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["ops"])
async def health() -> HealthResponse:
    """
    Returns 200 with {"status": "ok", "db": "connected"} when everything
    is healthy. Useful as a Docker / Render health-check endpoint.
    """
    db_ok = await check_db_health()
    return HealthResponse(
        status="ok" if db_ok else "degraded",
        db="connected" if db_ok else "error",
    )


@app.post("/ask", response_model=AskResponse, tags=["rag"])
async def ask(request: AskRequest) -> AskResponse:
    """
    Accept a natural-language question, run the RAG pipeline, return an answer
    with document + page citations.

    Body: { "question": "What is the best irrigation schedule for rice?" }
    """
    logger.info("question=%r", request.question)
    try:
        response = await answer_question(request.question)
        logger.info(
            "cached=%s  latency=%.0fms  tokens=%d",
            response.cached,
            response.latency_ms,
            response.tokens_used,
        )
        return response
    except Exception as exc:
        logger.exception("Unhandled error in /ask")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
