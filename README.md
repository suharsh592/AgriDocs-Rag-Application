# AgriDocs 🌾

**RAG Q&A over agronomy PDFs — answers with document + page citations.**

Ask natural-language questions about your crop-science documents and get answers grounded exclusively in the uploaded material, each citing the exact source document and page number. Includes an automated LLM-as-judge evaluation harness.

---

## Tech stack

| Layer | Technology |
|---|---|
| API | Python 3.11 · FastAPI · async SQLAlchemy |
| Vector DB | PostgreSQL 16 + pgvector (via Docker) |
| Embeddings | Google Gemini `text-embedding-004` (768-dim) |
| Generation | Google Gemini `gemini-1.5-flash` |
| Frontend | React 18 + Vite |
| Config | `.env` only — no hardcoded secrets |

---

## Project structure

```
agridocs/
├── docker-compose.yml          # Postgres + pgvector container
├── .gitignore
├── README.md
│
├── backend/                    # ── Python / FastAPI service ──
│   ├── .env.example            # backend env template (DB_URL, GEMINI_API_KEY)
│   ├── requirements.txt
│   ├── app/
│   │   ├── __init__.py
│   │   ├── config.py           # pydantic-settings — reads .env
│   │   ├── db.py               # async SQLAlchemy engine + health check
│   │   ├── models.py           # Pydantic request/response models
│   │   ├── schema.sql          # DB schema (auto-run on container start)
│   │   ├── llm.py              # all Gemini calls (embed + generate + judge)
│   │   ├── ingest.py           # PDF → chunks → embeddings → Postgres (CLI)
│   │   ├── retrieval.py        # cosine search in pgvector
│   │   ├── ask.py              # RAG pipeline + TTL cache
│   │   └── main.py             # FastAPI app + routes
│   └── evals/
│       ├── golden.json         # 20 reference Q&A pairs
│       └── run_evals.py        # LLM-as-judge evaluation harness
│
└── frontend/                   # ── React + Vite SPA ──
    ├── .env.example            # frontend env template (VITE_API_URL)
    ├── package.json
    ├── vite.config.js
    ├── index.html
    └── src/
        ├── main.jsx
        ├── App.jsx
        └── App.css
```

---

## Architecture overview

```
User ──► React SPA (Vite)
              │  POST /ask  { question }
              ▼
         FastAPI  (backend/app/main.py)
              │
      ┌───────┴────────┐
      │                │
 retrieval.py       llm.py (Gemini)
 embed query        embed_query()
      │                │
      ▼                │
 pgvector (Postgres)   │
 cosine search         │
 top-k chunks ─────────┘
              │
          ask.py
      build grounded prompt
              │
          llm.py
      generate_answer()  ──► Gemini Flash
              │
         AskResponse
      { answer, citations,
        latency_ms, tokens_used }
```

### Key design decisions

| Decision | Why |
|---|---|
| pgvector for vector storage | Keeps everything in one DB — no separate vector store to manage |
| IVFFlat index | Fast ANN search; good to ~1 M vectors without HNSW complexity |
| 768-dim embeddings (text-embedding-004) | Google's best retrieval embedding; free tier available |
| Gemini Flash for generation | Fast, cheap, good quality; easy to upgrade to Pro |
| 500-token chunks / 50-token overlap | Overlap prevents answers from being lost at chunk boundaries |
| TTLCache (in-memory) | Zero latency + zero cost for repeated questions |
| asyncpg + async SQLAlchemy | Non-blocking I/O; FastAPI serves concurrent requests without stalling |
| LLM-as-judge for evals | Scales without human annotation; correlates well with human ratings |

---

## Phase 1 — Run locally

### Prerequisites

- Docker Desktop running
- Python 3.11+
- Node.js 20+ (for the frontend)
- A free [Google Gemini API key](https://aistudio.google.com/app/apikey)

> **Convention:** `docker compose` runs from the **repo root**. All Python
> commands (`uvicorn`, `ingest`, `evals`) run from inside **`backend/`**. The
> frontend runs from inside **`frontend/`**.

### 1. Configure the backend environment

```bash
cd backend
cp .env.example .env          # Windows: copy .env.example .env
# Open .env and set GEMINI_API_KEY=your_actual_key
cd ..
```

### 2. Start Postgres with pgvector (from repo root)

```bash
docker compose up -d
docker compose ps             # STATUS should show "healthy" after ~10 s
```

The first start automatically runs `backend/app/schema.sql`, which creates the
`vector` extension and both tables.

### 3. Install backend dependencies

```bash
cd backend
python -m pip install -r requirements.txt
```

### 4. Start the API (from backend/)

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000/health` — you should see:

```json
{ "status": "ok", "db": "connected" }
```

Interactive API docs are at `http://localhost:8000/docs`.

### 5. Ingest a PDF (from backend/)

Place any agronomy PDF (e.g. an FAO crop guide) somewhere accessible, then:

```bash
python -m app.ingest path/to/your_document.pdf
# Optional source URL for citation provenance:
python -m app.ingest path/to/file.pdf --source-url https://origin.url
```

The script prints progress every 10 chunks. Embedding ~100 chunks takes about
30–60 seconds depending on PDF size and Gemini rate limits.

### 6. Ask a question

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d "{\"question\": \"What is the optimal soil pH for wheat?\"}"
```

Or use the React UI:

```bash
cd frontend
npm install
npm run dev                   # opens http://localhost:5173
```

### 7. Run the evaluation harness (from backend/)

Make sure the API is running and at least one PDF is ingested, then:

```bash
cd backend
python evals/run_evals.py
# Optional: python evals/run_evals.py --api-url http://localhost:8000
```

Output: per-question relevance + grounding scores (1–5) and an overall average.

---

## Tuning parameters (via backend/.env)

| Variable | Default | Effect |
|---|---|---|
| `CHUNK_SIZE` | 500 | Tokens per chunk; smaller = more precise retrieval, more chunks |
| `CHUNK_OVERLAP` | 50 | Overlap tokens; increase if answers straddle boundaries |
| `TOP_K` | 5 | Chunks retrieved per query; increase for broader context |
| `CACHE_TTL` | 3600 | Seconds before a cached answer expires |

---

## Phase 2 — Cloud deployment (env-var-only changes, zero code changes)

Switching from local to cloud requires **only** updating environment variables.
No Python or React code changes needed.

### Database → Supabase (pgvector)

1. Create a project on [supabase.com](https://supabase.com).
2. In the SQL editor, run the contents of `backend/app/schema.sql` once.
3. Copy the **Session-mode** connection string from Project Settings → Database
   and adapt it to the asyncpg driver:
   ```
   postgresql+asyncpg://postgres:<password>@db.<project-ref>.supabase.co:5432/postgres
   ```

### Backend → Render

1. Create a new **Web Service** on [render.com](https://render.com).
2. Connect this repo and set:
   - **Root Directory:** `backend`
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
3. Add environment variables in the Render dashboard:
   ```
   DB_URL=<Supabase connection string from above>
   GEMINI_API_KEY=<your key>
   ```

### Frontend → Vercel

1. Import this repo into [vercel.com](https://vercel.com).
2. Framework preset: **Vite**. **Root Directory:** `frontend`.
3. Add one environment variable:
   ```
   VITE_API_URL=https://your-render-app.onrender.com
   ```
4. Deploy. Vercel runs `npm run build` automatically.

### Phase 2 architecture

```
Browser → Vercel CDN (React SPA)
              │  VITE_API_URL
              ▼
         Render (FastAPI)   ──► Gemini API
              │  DB_URL
              ▼
         Supabase (Postgres + pgvector)
```

**The only difference between Phase 1 and Phase 2 is which values live in the
environment.** The application code is byte-for-byte identical.

---

## Common issues

| Symptom | Fix |
|---|---|
| `docker compose up` fails | Ensure Docker Desktop is running; check port 5432 is free |
| `GET /health` → `"db": "error"` | Container not yet healthy — wait 10 s and retry |
| Ingest hangs at embedding | Gemini free tier has per-minute limits; let it retry |
| `/ask` returns "No relevant documents" | Ingest a PDF first; confirm rows exist via `docker compose exec db psql -U agridocs -c "SELECT COUNT(*) FROM chunks;"` |
| Eval scores all 0 | Check `GEMINI_API_KEY` in `backend/.env`; the API must be running |
