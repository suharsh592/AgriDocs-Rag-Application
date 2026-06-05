"""
Core RAG pipeline: retrieve relevant chunks → build grounded prompt → generate answer.

Three concerns handled here:
  1. Grounding: the prompt explicitly forbids the model from going beyond the
     provided context, reducing hallucinations.
  2. Citations: each context block is labelled [Source N: file, page], so the
     model can reference it inline and we can parse the sources from the chunks.
  3. Caching: identical (case-folded, stripped) questions are served from an
     in-memory TTLCache, avoiding repeat Gemini calls and reducing latency.
"""
import hashlib
import time

from cachetools import TTLCache

from .config import settings
from .db import AsyncSessionLocal
from .llm import generate_answer
from .models import AskResponse, Citation, ChunkResult
from .retrieval import retrieve

# In-memory cache: up to 256 entries, each lives for `cache_ttl` seconds.
# TTLCache from cachetools automatically evicts stale entries on access.
_cache: TTLCache = TTLCache(maxsize=256, ttl=settings.cache_ttl)


def _cache_key(question: str) -> str:
    """Stable hash of the normalised question text."""
    normalised = question.strip().lower()
    return hashlib.sha256(normalised.encode()).hexdigest()


def _build_prompt(question: str, chunks: list[ChunkResult]) -> str:
    """
    Assemble the grounded RAG prompt.

    Each chunk is wrapped in a labelled block so the model knows exactly which
    source it is reading. The instruction 'cite your sources using [Source N]'
    is the only formatting rule — the model decides where the citations go.
    """
    context_blocks = []
    for i, chunk in enumerate(chunks, 1):
        header = f"[Source {i}: {chunk.doc_name}, page {chunk.page}]"
        context_blocks.append(f"{header}\n{chunk.content}")
    context = "\n\n---\n\n".join(context_blocks)

    return f"""You are an expert agronomist assistant. Answer the question using ONLY the context provided below.
If the answer cannot be found in the context, respond exactly with:
"I don't have enough information in the provided documents to answer this question."

Always cite the sources you used with inline references like [Source 1] or [Source 2, Source 3].

CONTEXT:
{context}

QUESTION: {question}

ANSWER:"""


async def answer_question(question: str) -> AskResponse:
    """
    Full RAG pipeline for one question.
    Returns a cached response if the question was seen recently.
    """
    key = _cache_key(question)

    # ── Cache hit ──────────────────────────────────────────────────────────────
    if key in _cache:
        return AskResponse(**_cache[key], cached=True)

    start = time.time()

    # ── Retrieval ──────────────────────────────────────────────────────────────
    async with AsyncSessionLocal() as session:
        chunks = await retrieve(question, session, k=settings.top_k)

    if not chunks:
        return AskResponse(
            answer="No relevant documents found. Please ingest some agronomy PDFs first.",
            citations=[],
            latency_ms=0.0,
            tokens_used=0,
        )

    # ── Generation ─────────────────────────────────────────────────────────────
    prompt = _build_prompt(question, chunks)
    answer_text, tokens = await generate_answer(prompt)

    latency_ms = round((time.time() - start) * 1000, 2)

    # ── Citations (deduplicated, order-preserved) ──────────────────────────────
    # We surface every chunk that was fed to the model as a potential citation.
    # The model decides which ones it actually used inline; we list all of them
    # so the UI can render them as clickable references.
    seen: set[tuple[str, int]] = set()
    citations: list[Citation] = []
    for chunk in chunks:
        cp = (chunk.doc_name, chunk.page)
        if cp not in seen:
            seen.add(cp)
            citations.append(Citation(doc=chunk.doc_name, page=chunk.page))

    response = AskResponse(
        answer=answer_text,
        citations=citations,
        cached=False,
        latency_ms=latency_ms,
        tokens_used=tokens,
    )

    # Cache the plain dict (exclude `cached` flag; it's always False at store time)
    _cache[key] = response.model_dump(exclude={"cached"})

    return response
