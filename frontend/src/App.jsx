import { useEffect, useMemo, useState } from 'react'

const rankingModes = [
  { value: 'hybrid', label: 'Hybrid' },
  { value: 'bm25', label: 'BM25' },
  { value: 'semantic', label: 'Semantic' },
  { value: 'tf_idf', label: 'TF-IDF' },
]

const apiBase = ''

export default function App() {
  const [query, setQuery] = useState('')
  const [mode, setMode] = useState('hybrid')
  const [suggestions, setSuggestions] = useState([])
  const [results, setResults] = useState([])
  const [loading, setLoading] = useState(false)
  const [activeSuggestion, setActiveSuggestion] = useState(-1)
  const [message, setMessage] = useState('Search AG News with hybrid, BM25, TF-IDF, or semantic ranking.')

  const trimmedQuery = useMemo(() => query.trim(), [query])

  useEffect(() => {
    if (!trimmedQuery) {
      setSuggestions([])
      return
    }

    const controller = new AbortController()
    const timer = window.setTimeout(async () => {
      try {
        const response = await fetch(`${apiBase}/api/suggestions?prefix=${encodeURIComponent(trimmedQuery)}&limit=5`, {
          signal: controller.signal,
        })
        const data = await response.json()
        setSuggestions(data.suggestions || [])
      } catch (error) {
        if (error.name !== 'AbortError') {
          setSuggestions([])
        }
      }
    }, 180)

    return () => {
      controller.abort()
      window.clearTimeout(timer)
    }
  }, [trimmedQuery])

  async function runSearch(nextQuery = query, nextMode = mode) {
    const actualQuery = nextQuery.trim()
    if (!actualQuery) {
      setResults([])
      setMessage('Type a query to search.')
      return
    }

    setLoading(true)
    setMessage('Searching ranked documents...')
    try {
      const response = await fetch(
        `${apiBase}/api/search?q=${encodeURIComponent(actualQuery)}&limit=10&mode=${encodeURIComponent(nextMode)}`,
      )
      const data = await response.json()
      setResults(data.results || [])
      setMessage(`Showing ${data.results?.length || 0} results for ${data.query}.`)
    } catch (error) {
      setMessage('Search failed. Make sure the FastAPI backend is running on port 8000.')
      setResults([])
    } finally {
      setLoading(false)
    }
  }

  function chooseSuggestion(value) {
    setQuery(value)
    setSuggestions([])
    runSearch(value, mode)
  }

  function handleKeyDown(event) {
    if (!suggestions.length) {
      if (event.key === 'Enter') {
        runSearch()
      }
      return
    }

    if (event.key === 'ArrowDown') {
      event.preventDefault()
      setActiveSuggestion((current) => (current + 1) % suggestions.length)
      return
    }

    if (event.key === 'ArrowUp') {
      event.preventDefault()
      setActiveSuggestion((current) => (current - 1 + suggestions.length) % suggestions.length)
      return
    }

    if (event.key === 'Enter') {
      event.preventDefault()
      if (activeSuggestion >= 0) {
        chooseSuggestion(suggestions[activeSuggestion].text)
        return
      }
      runSearch()
    }
  }

  return (
    <div className="app-shell">
      <div className="background-glow background-glow-left" />
      <div className="background-glow background-glow-right" />

      <main className="card">
        <section className="hero">
          <p className="eyebrow">Search Engine UI</p>
          <h1>Fast search, ranked three ways.</h1>
          <p className="subtitle">Use the search bar, pick a ranking mode, and inspect the results with live autocomplete.</p>
        </section>

        <section className="search-panel">
          <div className="controls-row">
            <div className="search-box-wrap">
              <input
                className="search-box"
                value={query}
                onChange={(event) => {
                  setQuery(event.target.value)
                  setActiveSuggestion(-1)
                }}
                onKeyDown={handleKeyDown}
                placeholder="Search articles, e.g. world politics or 'apple launches'"
              />
              {suggestions.length > 0 && (
                <div className="suggestions-dropdown">
                  {suggestions.map((item, index) => (
                    <button
                      key={`${item.text}-${index}`}
                      className={index === activeSuggestion ? 'suggestion active' : 'suggestion'}
                      onMouseEnter={() => setActiveSuggestion(index)}
                      onMouseDown={(event) => event.preventDefault()}
                      onClick={() => chooseSuggestion(item.text)}
                    >
                      <span>{item.text}</span>
                      <span className="suggestion-meta">{Math.round(item.frequency)}</span>
                    </button>
                  ))}
                </div>
              )}
            </div>

            <button className="search-button" onClick={() => runSearch()} disabled={loading}>
              {loading ? 'Searching...' : 'Search'}
            </button>
          </div>

          <div className="mode-row">
            {rankingModes.map((item) => (
              <button
                key={item.value}
                className={mode === item.value ? 'mode-pill active' : 'mode-pill'}
                onClick={() => {
                  setMode(item.value)
                  if (query.trim()) {
                    runSearch(query, item.value)
                  }
                }}
              >
                {item.label}
              </button>
            ))}
          </div>

          <p className="status-line">{message}</p>
        </section>

        <section className="results-panel">
          {results.length === 0 ? (
            <div className="empty-state">
              <p>No results yet.</p>
              <span>Try a query like <strong>stock market</strong> or <strong>world politics</strong>.</span>
            </div>
          ) : (
            <div className="results-list">
              {results.map((result, index) => (
                <article className="result-card" key={result.doc_id}>
                  <div className="result-header">
                    <span className="result-rank">#{index + 1}</span>
                    <span className="result-score">Score {result.score.toFixed(4)}</span>
                  </div>
                  <h2>{result.title}</h2>
                  <p>{result.snippet}</p>
                </article>
              ))}
            </div>
          )}
        </section>
      </main>
    </div>
  )
}
