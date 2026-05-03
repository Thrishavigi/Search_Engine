from __future__ import annotations

from dataclasses import dataclass
from statistics import mean


@dataclass(slots=True)
class RankingMetrics:
    precision: float
    recall: float
    f1: float
    average_precision: float


class MetricCalculator:
    @staticmethod
    def precision(retrieved: list[int], relevant: set[int], k: int | None = None) -> float:
        ranked = retrieved if k is None else retrieved[:k]
        if not ranked:
            return 0.0
        hits = sum(1 for doc_id in ranked if doc_id in relevant)
        return hits / len(ranked)

    @staticmethod
    def recall(retrieved: list[int], relevant: set[int], k: int | None = None) -> float:
        if not relevant:
            return 0.0
        ranked = retrieved if k is None else retrieved[:k]
        hits = sum(1 for doc_id in ranked if doc_id in relevant)
        return hits / len(relevant)

    @staticmethod
    def f1(precision: float, recall: float) -> float:
        if precision == 0.0 or recall == 0.0:
            return 0.0
        return 2 * precision * recall / (precision + recall)

    @staticmethod
    def average_precision(retrieved: list[int], relevant: set[int], k: int | None = None) -> float:
        if not relevant:
            return 0.0

        ranked = retrieved if k is None else retrieved[:k]
        hit_count = 0
        score_sum = 0.0

        for index, doc_id in enumerate(ranked, start=1):
            if doc_id not in relevant:
                continue
            hit_count += 1
            score_sum += hit_count / index

        return score_sum / len(relevant)

    @classmethod
    def evaluate(cls, retrieved: list[int], relevant: set[int], k: int | None = None) -> RankingMetrics:
        precision = cls.precision(retrieved, relevant, k=k)
        recall = cls.recall(retrieved, relevant, k=k)
        f1 = cls.f1(precision, recall)
        average_precision = cls.average_precision(retrieved, relevant, k=k)
        return RankingMetrics(precision=precision, recall=recall, f1=f1, average_precision=average_precision)

    @staticmethod
    def mean_average_precision(scores: list[float]) -> float:
        if not scores:
            return 0.0
        return mean(scores)
