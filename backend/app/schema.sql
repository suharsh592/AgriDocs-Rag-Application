-- Enable pgvector extension (provides the vector type and ANN operators)
CREATE EXTENSION IF NOT EXISTS vector;

-- One row per ingested PDF
CREATE TABLE IF NOT EXISTS documents (
    id         SERIAL PRIMARY KEY,
    name       TEXT NOT NULL,           -- original filename, e.g. "wheat_guide.pdf"
    source_url TEXT,                    -- optional origin URL
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- One row per text chunk extracted from a document
CREATE TABLE IF NOT EXISTS chunks (
    id          SERIAL PRIMARY KEY,
    document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    content     TEXT NOT NULL,          -- raw text of this chunk
    page        INTEGER NOT NULL,       -- source PDF page number (1-indexed)
    embedding   vector(768)             -- Gemini text-embedding-004 produces 768-dim vectors
);

-- IVFFlat index: approximate nearest-neighbor search using cosine distance.
-- "lists = 100" means 100 Voronoi cells — good up to ~1 M vectors.
-- Rebuild with higher lists count if the corpus grows large.
CREATE INDEX IF NOT EXISTS chunks_embedding_idx
    ON chunks USING ivfflat (embedding vector_cosine_ops)
    WITH (lists = 100);
