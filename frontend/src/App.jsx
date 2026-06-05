import { useState, useRef } from 'react'

// API base: empty string = same origin (works via Vite proxy in dev).
// In production set VITE_API_URL=https://your-render-app.onrender.com
const API = import.meta.env.VITE_API_URL ?? ''

// ── Sub-components ────────────────────────────────────────────────────────────

function CitationBadge({ citation, index }) {
  return (
    <span className="citation-badge" title={`${citation.doc} — page ${citation.page}`}>
      [{index}] {citation.doc} · p.{citation.page}
    </span>
  )
}

function AnswerCard({ data }) {
  if (!data) return null

  return (
    <div className="answer-card">
      {/* Meta bar */}
      <div className="answer-meta">
        {data.cached && <span className="tag tag-cached">cached</span>}
        {!data.cached && (
          <span className="tag tag-latency">{data.latency_ms.toFixed(0)} ms</span>
        )}
        {data.tokens_used > 0 && (
          <span className="tag tag-tokens">{data.tokens_used.toLocaleString()} tokens</span>
        )}
      </div>

      {/* Answer text — preserve newlines */}
      <p className="answer-text">{data.answer}</p>

      {/* Citations */}
      {data.citations.length > 0 && (
        <div className="citations">
          <span className="citations-label">Sources</span>
          <div className="citations-list">
            {data.citations.map((c, i) => (
              <CitationBadge key={`${c.doc}-${c.page}`} citation={c} index={i + 1} />
            ))}
          </div>
        </div>
      )}
    </div>
  )
}

function ErrorBanner({ message }) {
  return <div className="error-banner">⚠ {message}</div>
}

// ── Main App ──────────────────────────────────────────────────────────────────

export default function App() {
  const [question, setQuestion] = useState('')
  const [answer, setAnswer]     = useState(null)
  const [loading, setLoading]   = useState(false)
  const [error, setError]       = useState(null)
  const inputRef = useRef(null)

  async function handleAsk(e) {
    e.preventDefault()
    const q = question.trim()
    if (!q) return

    setLoading(true)
    setError(null)
    setAnswer(null)

    try {
      const res = await fetch(`${API}/ask`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question: q }),
      })

      if (!res.ok) {
        const body = await res.json().catch(() => ({}))
        throw new Error(body.detail ?? `HTTP ${res.status}`)
      }

      setAnswer(await res.json())
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  function handleClear() {
    setQuestion('')
    setAnswer(null)
    setError(null)
    inputRef.current?.focus()
  }

  return (
    <div className="app">
      {/* Header */}
      <header className="header">
        <span className="logo">🌾</span>
        <div>
          <h1 className="title">AgriDocs</h1>
          <p className="subtitle">Ask anything about your agronomy documents</p>
        </div>
      </header>

      {/* Search form */}
      <form className="search-form" onSubmit={handleAsk}>
        <textarea
          ref={inputRef}
          className="search-input"
          rows={3}
          placeholder="e.g. What is the optimal soil pH for wheat cultivation?"
          value={question}
          onChange={e => setQuestion(e.target.value)}
          onKeyDown={e => {
            // Ctrl+Enter or Cmd+Enter submits
            if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') handleAsk(e)
          }}
          disabled={loading}
        />
        <div className="button-row">
          <button type="submit" className="btn btn-primary" disabled={loading || !question.trim()}>
            {loading ? 'Searching…' : 'Ask'}
          </button>
          {(answer || error) && (
            <button type="button" className="btn btn-ghost" onClick={handleClear}>
              Clear
            </button>
          )}
        </div>
      </form>

      {/* Loading spinner */}
      {loading && (
        <div className="spinner-wrap">
          <div className="spinner" />
          <span>Retrieving from documents…</span>
        </div>
      )}

      {/* Error */}
      {error && <ErrorBanner message={error} />}

      {/* Answer */}
      <AnswerCard data={answer} />

      <footer className="footer">
        Powered by Gemini + pgvector · AgriDocs v1.0
      </footer>
    </div>
  )
}
