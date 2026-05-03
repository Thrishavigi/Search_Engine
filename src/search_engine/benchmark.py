from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .engine import SearchEngine
from .loader import AG_NEWS_LABELS
from .metrics import MetricCalculator, RankingMetrics
from .models import Document


@dataclass(slots=True)
class BenchmarkQuery:
    query: str
    relevant_label: str


@dataclass(slots=True)
class StrategyBenchmarkResult:
    strategy: str
    metrics: RankingMetrics


DEFAULT_BENCHMARK_QUERIES: list[BenchmarkQuery] = [
    BenchmarkQuery(query="world politics election government", relevant_label="World"),
    BenchmarkQuery(query="football match team championship", relevant_label="Sports"),
    BenchmarkQuery(query="stock market company earnings", relevant_label="Business"),
    BenchmarkQuery(query="smartphone computer internet technology", relevant_label="Sci/Tech"),
]


class BenchmarkRunner:
    def __init__(self, documents: Iterable[Document]) -> None:
        self.documents = list(documents)
        self.engine = SearchEngine()
        self.engine.build(self.documents)

    def run(self, queries: list[BenchmarkQuery] | None = None, limit: int = 10) -> dict[str, StrategyBenchmarkResult]:
        benchmark_queries = queries or DEFAULT_BENCHMARK_QUERIES
        results: dict[str, StrategyBenchmarkResult] = {}

        for strategy in ("tf_idf", "bm25", "semantic"):
            per_query_ap: list[float] = []
            per_query_precision: list[float] = []
            per_query_recall: list[float] = []
            per_query_f1: list[float] = []

            for benchmark_query in benchmark_queries:
                retrieved = self._retrieve(strategy, benchmark_query.query, limit=limit)
                relevant = self._relevant_documents(benchmark_query.relevant_label)
                metrics = MetricCalculator.evaluate(retrieved, relevant, k=limit)
                per_query_ap.append(metrics.average_precision)
                per_query_precision.append(metrics.precision)
                per_query_recall.append(metrics.recall)
                per_query_f1.append(metrics.f1)

            averaged_metrics = RankingMetrics(
                precision=sum(per_query_precision) / len(per_query_precision) if per_query_precision else 0.0,
                recall=sum(per_query_recall) / len(per_query_recall) if per_query_recall else 0.0,
                f1=sum(per_query_f1) / len(per_query_f1) if per_query_f1 else 0.0,
                average_precision=MetricCalculator.mean_average_precision(per_query_ap),
            )
            results[strategy] = StrategyBenchmarkResult(strategy=strategy, metrics=averaged_metrics)

        return results

    def compare(self, queries: list[BenchmarkQuery] | None = None, limit: int = 10) -> list[StrategyBenchmarkResult]:
        benchmark_results = self.run(queries=queries, limit=limit)
        return [benchmark_results[strategy] for strategy in ("tf_idf", "bm25", "semantic")]

    def _retrieve(self, strategy: str, query: str, limit: int) -> list[int]:
        if strategy == "tf_idf":
            return [result.doc_id for result in self.engine.search_tf_idf(query, limit=limit)]
        if strategy == "bm25":
            return [result.doc_id for result in self.engine.search_bm25(query, limit=limit)]
        return [result.doc_id for result in self.engine.search_semantic(query, limit=limit)]

    def _relevant_documents(self, label: str) -> set[int]:
        return {document.doc_id for document in self.documents if document.label == label}


def build_label_queries() -> list[BenchmarkQuery]:
    return [
        BenchmarkQuery(query="world politics government war", relevant_label=AG_NEWS_LABELS[0]),
        BenchmarkQuery(query="sports team match championship", relevant_label=AG_NEWS_LABELS[1]),
        BenchmarkQuery(query="business stock market earnings", relevant_label=AG_NEWS_LABELS[2]),
        BenchmarkQuery(query="technology computer internet smartphone", relevant_label=AG_NEWS_LABELS[3]),
    ]
