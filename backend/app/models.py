"""
Pydantic v2 models used for API request/response validation and internal data.

Pydantic v2 validates at parse time and raises clear errors — no silent bugs
where a string slips through where a list was expected.
"""
from pydantic import BaseModel, Field


# ── API models ────────────────────────────────────────────────────────────────

class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)


class Citation(BaseModel):
    doc: str        # document filename, e.g. "wheat_guide.pdf"
    page: int       # 1-indexed PDF page number


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation]
    cached: bool = False         # True when served from in-memory cache
    latency_ms: float = 0.0     # wall-clock time for the full pipeline
    tokens_used: int = 0         # Gemini token count (0 if cached)


class HealthResponse(BaseModel):
    status: str   # "ok" | "degraded"
    db: str       # "connected" | "error"


# ── Internal models (not serialised to API consumers) ────────────────────────

class ChunkResult(BaseModel):
    """One retrieved chunk from pgvector similarity search."""
    content: str
    doc_name: str
    page: int
    score: float    # cosine similarity (0–1, higher = more relevant)
