"""
Retrieval: embed a query, find the top-k most similar chunks in pgvector.

The key SQL operator is <=>  (cosine *distance*, 0 = identical, 2 = opposite).
We ORDER BY distance ASC and expose the result as a similarity score:
    score = 1 - cosine_distance   (range 0–1, higher = more relevant)

Why cosine similarity?
  It measures the *angle* between vectors, ignoring magnitude. A long document
  chunk and a short query produce vectors of very different norms; cosine
  similarity still captures semantic similarity correctly.

Why IVFFlat vs HNSW?
  IVFFlat is the default in pgvector and works well up to a few hundred thousand
  vectors. HNSW is faster at query time but uses more memory and is slower to
  build. For an MVP, IVFFlat is the right tradeoff.
"""
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from .llm import embed_query
from .models import ChunkResult


async def retrieve(
    query: str,
    session: AsyncSession,
    k: int = 5,
) -> list[ChunkResult]:
    """
    Embed `query` and return the `k` most similar chunks with their scores.
    """
    query_vec = await embed_query(query)
    # pgvector requires the vector as a bracketed string literal
    vec_str = "[" + ",".join(f"{v:.8f}" for v in query_vec) + "]"

    rows = await session.execute(
        text("""
            SELECT
                c.content,
                d.name                                    AS doc_name,
                c.page,
                1 - (c.embedding <=> :vec::vector)        AS score
            FROM   chunks    c
            JOIN   documents d ON d.id = c.document_id
            ORDER  BY c.embedding <=> :vec::vector        -- ascending distance
            LIMIT  :k
        """),
        {"vec": vec_str, "k": k},
    )

    return [
        ChunkResult(
            content=row.content,
            doc_name=row.doc_name,
            page=row.page,
            score=float(row.score),
        )
        for row in rows.mappings()
    ]
