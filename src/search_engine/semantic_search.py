from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from math import sqrt
from threading import RLock
from typing import Iterable

from .models import Document


@dataclass(slots=True)
class SemanticScore:
    doc_id: int
    score: float


class SemanticSearchIndex:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._model = None
        self._disabled = False
        self.document_vectors: dict[int, list[float]] = {}
        self._query_vector_cache: OrderedDict[str, list[float]] = OrderedDict()
        self._query_cache_limit = 256
        self._cache_lock = RLock()

    def rebuild(self, documents: Iterable[Document]) -> None:
        document_list = list(documents)
        self.document_vectors = {}
        if not document_list:
            return

        model = self._load_model()
        if model is None:
            return

        texts = [self._document_text(document) for document in document_list]
        vectors = model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)

        for document, vector in zip(document_list, vectors):
            self.document_vectors[document.doc_id] = self._to_vector(vector)

    def score_candidates(self, query_text: str, candidate_ids: Iterable[int]) -> dict[int, float]:
        normalized_query = query_text.strip()
        if not normalized_query or not self.document_vectors:
            return {}

        model = self._load_model()
        if model is None:
            return {}

        query_vector = self._query_vector(normalized_query, model)
        scores: dict[int, float] = {}

        for doc_id in candidate_ids:
            document_vector = self.document_vectors.get(doc_id)
            if document_vector is None:
                continue
            scores[doc_id] = self._cosine_similarity(query_vector, document_vector)

        return scores

    def similarity(self, query_text: str, doc_id: int) -> float:
        scores = self.score_candidates(query_text, [doc_id])
        return scores.get(doc_id, 0.0)

    def clear_query_cache(self) -> None:
        with self._cache_lock:
            self._query_vector_cache.clear()

    def _load_model(self):
        if self._disabled:
            return None

        if self._model is not None:
            return self._model

        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            self._disabled = True
            return None

        self._model = SentenceTransformer(self.model_name)
        return self._model

    def _document_text(self, document: Document) -> str:
        return f"{document.title}. {document.text}".strip()

    def _query_vector(self, query_text: str, model) -> list[float]:
        with self._cache_lock:
            cached_vector = self._query_vector_cache.get(query_text)
            if cached_vector is not None:
                self._query_vector_cache.move_to_end(query_text)
                return cached_vector

        vector = self._to_vector(model.encode([query_text], normalize_embeddings=True, show_progress_bar=False)[0])

        with self._cache_lock:
            self._query_vector_cache[query_text] = vector
            self._query_vector_cache.move_to_end(query_text)
            while len(self._query_vector_cache) > self._query_cache_limit:
                self._query_vector_cache.popitem(last=False)

        return vector

    def _to_vector(self, vector) -> list[float]:
        return [float(value) for value in vector]

    def _dot_product(self, left: list[float], right: list[float]) -> float:
        return sum(left_value * right_value for left_value, right_value in zip(left, right))

    def _cosine_similarity(self, left: list[float], right: list[float]) -> float:
        denominator = sqrt(sum(value * value for value in left)) * sqrt(sum(value * value for value in right))
        if denominator == 0.0:
            return 0.0
        return self._dot_product(left, right) / denominator
