"""
All Gemini API calls live here.

Why one module?
  Keeping every LLM interaction in one place makes it trivial to swap models,
  add retry logic, or insert a cost-tracking layer without touching business code.

Why asyncio.to_thread?
  The google-generativeai SDK is synchronous. Calling it directly inside an
  async def would block the entire event loop. to_thread() offloads the call
  to a thread-pool worker so FastAPI can continue handling other requests.
"""
import asyncio
import json

import google.generativeai as genai

from .config import settings

# Configure the SDK once at import time
genai.configure(api_key=settings.gemini_api_key)

EMBED_MODEL = "models/text-embedding-004"   # 768-dim, free tier available
GEN_MODEL   = "gemini-1.5-flash"            # fast + cheap; upgrade to Pro for accuracy


async def embed_text(text: str) -> list[float]:
    """
    Embed a document chunk.
    task_type="retrieval_document" tells Gemini this vector will be stored
    and matched against query vectors — it produces better recall than generic.
    """
    result = await asyncio.to_thread(
        genai.embed_content,
        model=EMBED_MODEL,
        content=text,
        task_type="retrieval_document",
    )
    return result["embedding"]


async def embed_query(query: str) -> list[float]:
    """
    Embed a user question.
    task_type="retrieval_query" is the counterpart to retrieval_document —
    using mismatched task types degrades recall.
    """
    result = await asyncio.to_thread(
        genai.embed_content,
        model=EMBED_MODEL,
        content=query,
        task_type="retrieval_query",
    )
    return result["embedding"]


async def generate_answer(prompt: str) -> tuple[str, int]:
    """
    Send a grounded prompt to Gemini Flash and return (answer_text, token_count).
    Token count comes from usage_metadata and is used for cost/perf logging.
    """
    model = genai.GenerativeModel(GEN_MODEL)
    response = await asyncio.to_thread(model.generate_content, prompt)
    tokens = (
        response.usage_metadata.total_token_count
        if response.usage_metadata else 0
    )
    return response.text, tokens


async def judge_answer(question: str, expected: str, actual: str) -> dict:
    """
    LLM-as-judge: asks Gemini to score an answer 1-5 on relevance and grounding.
    Returns a dict {"relevance": int, "grounding": int, "reasoning": str}.

    Why LLM-as-judge?
      Human annotation is expensive and slow. An LLM judge correlates well
      with human ratings for RAG quality evaluation (see RAGAS paper).
    """
    prompt = f"""You are an expert evaluator for an agricultural Q&A system.

Question:        {question}
Expected Answer: {expected}
Actual Answer:   {actual}

Score the Actual Answer on a scale of 1-5 for each dimension:
- relevance:  Does it address the question asked?
- grounding:  Is it factually consistent with the Expected Answer?

Respond with ONLY valid JSON, no markdown:
{{"relevance": <1-5>, "grounding": <1-5>, "reasoning": "<one sentence>"}}"""

    model = genai.GenerativeModel(GEN_MODEL)
    response = await asyncio.to_thread(model.generate_content, prompt)

    # Strip markdown code fences if the model wraps the JSON
    raw = response.text.strip()
    if raw.startswith("```"):
        parts = raw.split("```")
        raw = parts[1].lstrip("json").strip() if len(parts) > 1 else raw

    return json.loads(raw)
