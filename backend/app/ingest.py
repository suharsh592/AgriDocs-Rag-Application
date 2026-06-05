"""
PDF ingestion pipeline — run from the project root:

    python -m app.ingest path/to/file.pdf [--source-url https://...]

What it does:
  1. Extract text page-by-page with pypdf.
  2. Split the full token stream into overlapping chunks (tiktoken counts tokens).
  3. Embed each chunk with Gemini text-embedding-004.
  4. Insert one row into `documents` and N rows into `chunks`.

Why overlapping chunks?
  A question's answer may straddle a chunk boundary. Overlap (50 tokens) means
  the boundary text appears in two consecutive chunks, so at least one will be
  retrieved even if the match is split.

Why tiktoken for counting?
  We want stable token counts without importing the OpenAI SDK at runtime.
  cl100k_base is a good proxy; the exact model doesn't matter for chunking,
  only the relative size does.
"""
import argparse
import asyncio
import time
from pathlib import Path

import tiktoken
from pypdf import PdfReader
from sqlalchemy import text

from .config import settings
from .db import AsyncSessionLocal
from .llm import embed_text

# Tokenizer used purely for counting/splitting — not tied to Gemini billing.
_enc = tiktoken.get_encoding("cl100k_base")


# ── Chunking ──────────────────────────────────────────────────────────────────

def _chunk_pages(
    pages: list[tuple[int, str]],
    chunk_size: int,
    overlap: int,
) -> list[dict]:
    """
    Flatten (page_num, text) pairs into a single token stream, then slide a
    window of `chunk_size` tokens with `overlap` tokens of step-back.

    Each chunk records the page number of its *first* token so the citation
    points to where the answer starts.
    """
    # Build a flat list of (token_id, page_num) pairs
    token_stream: list[tuple[int, int]] = []
    for page_num, page_text in pages:
        for tok in _enc.encode(page_text):
            token_stream.append((tok, page_num))

    chunks: list[dict] = []
    step = chunk_size - overlap   # how far we advance each iteration
    i = 0
    while i < len(token_stream):
        window = token_stream[i : i + chunk_size]
        token_ids = [t[0] for t in window]
        page_num  = window[0][1]            # page of the chunk's first token
        content   = _enc.decode(token_ids)
        chunks.append({"content": content, "page": page_num})
        i += step

    return chunks


# ── Main ingestion coroutine ───────────────────────────────────────────────────

async def ingest_pdf(pdf_path: str, source_url: str | None = None) -> None:
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    # ── 1. Extract text ────────────────────────────────────────────────────────
    print(f"[ingest] Reading {path.name} …")
    reader = PdfReader(str(path))
    pages: list[tuple[int, str]] = []
    for page_num, page in enumerate(reader.pages, start=1):
        text_content = page.extract_text() or ""
        if text_content.strip():
            pages.append((page_num, text_content))

    print(f"[ingest] {len(pages)} pages with extractable text (of {len(reader.pages)} total)")

    # ── 2. Chunk ───────────────────────────────────────────────────────────────
    chunks = _chunk_pages(pages, settings.chunk_size, settings.chunk_overlap)
    print(f"[ingest] {len(chunks)} chunks (size={settings.chunk_size}, overlap={settings.chunk_overlap})")

    # ── 3. Store document record ───────────────────────────────────────────────
    async with AsyncSessionLocal() as session:
        result = await session.execute(
            text(
                "INSERT INTO documents (name, source_url) "
                "VALUES (:name, :url) RETURNING id"
            ),
            {"name": path.name, "url": source_url},
        )
        doc_id: int = result.scalar_one()
        await session.commit()
        print(f"[ingest] Document id={doc_id} created")

    # ── 4. Embed + store chunks (batched commits every 10) ────────────────────
    async with AsyncSessionLocal() as session:
        for i, chunk in enumerate(chunks):
            t0 = time.time()
            embedding = await embed_text(chunk["content"])
            elapsed_ms = (time.time() - t0) * 1000

            # pgvector accepts the vector as a bracketed string: '[0.1,0.2,…]'
            vec_str = "[" + ",".join(f"{v:.8f}" for v in embedding) + "]"

            await session.execute(
                text(
                    "INSERT INTO chunks (document_id, content, page, embedding) "
                    "VALUES (:doc_id, :content, :page, :vec::vector)"
                ),
                {
                    "doc_id":  doc_id,
                    "content": chunk["content"],
                    "page":    chunk["page"],
                    "vec":     vec_str,
                },
            )

            # Commit in small batches to avoid a huge transaction
            if (i + 1) % 10 == 0 or i == len(chunks) - 1:
                await session.commit()
                print(f"[ingest]   {i + 1}/{len(chunks)} chunks stored ({elapsed_ms:.0f} ms last embed)")

    print(f"[ingest] Done. '{path.name}' ingested as {len(chunks)} chunks.")


# ── CLI entry point ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest a PDF into AgriDocs")
    parser.add_argument("pdf", help="Path to the PDF file")
    parser.add_argument("--source-url", default=None, help="Optional origin URL for citation")
    args = parser.parse_args()
    asyncio.run(ingest_pdf(args.pdf, args.source_url))
