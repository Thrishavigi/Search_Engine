from __future__ import annotations

from pathlib import Path

_SRC_PACKAGE = Path(__file__).resolve().parent.parent / "src" / "search_engine"
if str(_SRC_PACKAGE) not in __path__:
    __path__.append(str(_SRC_PACKAGE))

from .autocomplete import AutocompleteSuggestion, AutocompleteTrie
from .benchmark import BenchmarkQuery, BenchmarkRunner, StrategyBenchmarkResult, build_label_queries
from .engine import SearchEngine
from .index import InvertedIndex
from .loader import load_ag_news_documents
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
    "BenchmarkQuery",
    "BenchmarkRunner",
    "StrategyBenchmarkResult",
    "build_label_queries",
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
]
