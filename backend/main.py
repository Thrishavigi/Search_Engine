from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

APP_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = APP_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from search_engine import SearchEngine
from search_engine import Document
from search_engine import MetricCalculator

INDEX_PATH = APP_ROOT / "data" / "index.bin.gz"
DEFAULT_BUILD_LIMIT = int(os.getenv("SEARCH_ENGINE_BUILD_LIMIT", "100000"))
ENABLE_BUILD_ON_STARTUP = os.getenv("SEARCH_ENGINE_BUILD_ON_STARTUP", "true").lower() in {"1", "true", "yes"}

app = FastAPI(title="Search Engine API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_engine: SearchEngine | None = None


@app.on_event("startup")
def startup_event() -> None:
    global _engine
    _engine = _load_or_build_engine()


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/search")
def search(
    q: str = Query(..., min_length=1),
    limit: int = Query(10, ge=1, le=50),
    mode: Literal["hybrid", "bm25", "semantic", "tf_idf"] = "hybrid",
) -> dict:
    engine = _require_engine()
    if mode == "hybrid":
        results = engine.search_hybrid(q, limit=limit)
    elif mode == "bm25":
        results = engine.search_bm25(q, limit=limit)
    elif mode == "semantic":
        results = engine.search_semantic(q, limit=limit)
    else:
        results = engine.search_tf_idf(q, limit=limit)

    return {
        "query": q,
        "mode": mode,
        "limit": limit,
        "results": [
            {
                "doc_id": result.doc_id,
                "score": result.score,
                "title": result.title,
                "snippet": result.snippet,
            }
            for result in results
        ],
    }


@app.get("/api/suggestions")
def suggestions(prefix: str = Query(..., min_length=1), limit: int = Query(5, ge=1, le=20)) -> dict:
    engine = _require_engine()
    items = engine.suggest_queries(prefix, limit=limit)
    return {
        "prefix": prefix,
        "suggestions": [
            {"text": item.text, "frequency": item.frequency} for item in items
        ],
    }


@app.get("/api/correct")
def correct(word: str = Query(..., min_length=1)) -> dict:
    engine = _require_engine()
    suggestion = engine.suggest_correction(word)
    if suggestion is None:
        return {"input": word, "suggestion": None}
    return {
        "input": word,
        "suggestion": {
            "input_word": suggestion.input_word,
            "suggested_word": suggestion.suggested_word,
            "distance": suggestion.distance,
            "frequency": suggestion.frequency,
        },
    }


@app.get("/api/metrics/benchmark")
def benchmark(limit: int = Query(10, ge=1, le=50)) -> dict:
    engine = _require_engine()
    from search_engine import BenchmarkRunner, build_label_queries

    runner = BenchmarkRunner(engine.index.documents.values())
    results = runner.compare(build_label_queries(), limit=limit)
    return {
        "results": [
            {
                "strategy": result.strategy,
                "precision": result.metrics.precision,
                "recall": result.metrics.recall,
                "f1": result.metrics.f1,
                "map": result.metrics.average_precision,
            }
            for result in results
        ]
    }


@app.get("/api/query-metrics")
def query_metrics(q: str = Query(..., min_length=1), limit: int = Query(10, ge=1, le=50), mode: Literal["hybrid", "bm25", "semantic", "tf_idf"] = "hybrid") -> dict:
    engine = _require_engine()
    results = engine.search(q, limit=limit) if mode == "hybrid" else {
        "bm25": engine.search_bm25,
        "semantic": engine.search_semantic,
        "tf_idf": engine.search_tf_idf,
    }[mode](q, limit=limit)

    ranked_ids = [result.doc_id for result in results]
    relevant = _derived_relevant_documents(engine, q)
    metrics = MetricCalculator.evaluate(ranked_ids, relevant, k=limit)
    return {
        "query": q,
        "mode": mode,
        "precision": metrics.precision,
        "recall": metrics.recall,
        "f1": metrics.f1,
        "map": metrics.average_precision,
    }


def _derived_relevant_documents(engine: SearchEngine, query: str) -> set[int]:
    tokens = query.lower().split()
    labels = {document.label for document in engine.index.documents.values() if document.label}
    matched_labels = {label for label in labels if label and any(label.lower() in token or token in label.lower() for token in tokens)}
    if not matched_labels:
        return set()
    return {document.doc_id for document in engine.index.documents.values() if document.label in matched_labels}


def _require_engine() -> SearchEngine:
    global _engine
    if _engine is None:
        _engine = _load_or_build_engine()
    if _engine is None:
        raise HTTPException(status_code=503, detail="Search engine is not available")
    return _engine


def _load_or_build_engine() -> SearchEngine:
    if INDEX_PATH.exists():
        return SearchEngine.load(INDEX_PATH)

    if not ENABLE_BUILD_ON_STARTUP:
        return _build_fallback_engine()

    try:
        from search_engine import load_ag_news_documents
        documents = load_ag_news_documents(limit=DEFAULT_BUILD_LIMIT)
        engine = SearchEngine()
        engine.build(documents)
        engine.save(INDEX_PATH)
        return engine
    except Exception:
        return _build_fallback_engine()


def _build_fallback_engine() -> SearchEngine:
    documents = [
        Document(doc_id=1, title="World leaders meet for climate talks", text="Global leaders discuss climate policy, energy transition, and international cooperation.", label="World"),
        Document(doc_id=2, title="Local team wins championship final", text="The team secured a dramatic win in the championship match with a late goal.", label="Sports"),
        Document(doc_id=3, title="Stock market rallies after earnings report", text="Investors reacted to company earnings and market optimism across major indexes.", label="Business"),
        Document(doc_id=4, title="New smartphone launches with AI features", text="The device adds on-device AI, faster chips, and improved camera hardware.", label="Sci/Tech"),
        Document(doc_id=5, title="Government announces education reform plan", text="Policy changes target schools, teachers, and long-term public investment.", label="World"),
        Document(doc_id=6, title="Tech company unveils faster laptop", text="A refreshed laptop lineup brings better battery life and stronger performance.", label="Sci/Tech"),
    ]
    engine = SearchEngine()
    engine.build(documents)
    return engine
