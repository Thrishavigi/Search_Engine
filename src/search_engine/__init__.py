from __future__ import annotations

from .autocomplete import AutocompleteSuggestion, AutocompleteTrie
from .engine import SearchEngine
from .index import InvertedIndex
from .metrics import MetricCalculator, RankingMetrics
from .models import Document, SearchResult
from .semantic_search import SemanticScore, SemanticSearchIndex
from .spell_correction import SpellCorrector, SpellSuggestion
from .tokenizer import lemmatize_token, normalize_token, preprocess_text, stem_token, tokenize

__all__ = [
    "Document",
    "InvertedIndex",
    "AutocompleteSuggestion",
    "AutocompleteTrie",
    "MetricCalculator",
    "RankingMetrics",
    "SemanticScore",
    "SemanticSearchIndex",
    "SpellCorrector",
    "SpellSuggestion",
    "SearchEngine",
    "SearchResult",
    "lemmatize_token",
    "normalize_token",
    "preprocess_text",
    "stem_token",
    "tokenize",
    "load_ag_news_documents",
    "BenchmarkQuery",
    "BenchmarkRunner",
    "StrategyBenchmarkResult",
    "build_label_queries",
]


def __getattr__(name: str):
    if name == "load_ag_news_documents":
        from .loader import load_ag_news_documents

        return load_ag_news_documents

    if name in {"BenchmarkQuery", "BenchmarkRunner", "StrategyBenchmarkResult", "build_label_queries"}:
        from .benchmark import BenchmarkQuery, BenchmarkRunner, StrategyBenchmarkResult, build_label_queries

        mapping = {
            "BenchmarkQuery": BenchmarkQuery,
            "BenchmarkRunner": BenchmarkRunner,
            "StrategyBenchmarkResult": StrategyBenchmarkResult,
            "build_label_queries": build_label_queries,
        }
        return mapping[name]

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
