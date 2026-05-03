from __future__ import annotations

import os
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from typing import Iterable

from .autocomplete import AutocompleteSuggestion, AutocompleteTrie
from .index import InvertedIndex
from .models import Document, SearchResult
from .semantic_search import SemanticSearchIndex
from .spell_correction import SpellCorrector, SpellSuggestion
from .tokenizer import preprocess_query


@dataclass(slots=True)
class TermNode:
    term: str


@dataclass(slots=True)
class PhraseNode:
    terms: list[str]


@dataclass(slots=True)
class NotNode:
    child: object


@dataclass(slots=True)
class BinaryNode:
    operator: str
    left: object
    right: object


@dataclass(slots=True)
class QueryPlan:
    root: object | None
    query_terms: list[str]
    phrase_terms: list[list[str]]


class _LRUCache:
    def __init__(self, maxsize: int = 256) -> None:
        self.maxsize = maxsize
        self._data: OrderedDict[tuple[str, int], tuple[SearchResult, ...]] = OrderedDict()
        self._lock = RLock()

    def get(self, key: tuple[str, int]) -> tuple[SearchResult, ...] | None:
        with self._lock:
            value = self._data.get(key)
            if value is None:
                return None
            self._data.move_to_end(key)
            return value

    def set(self, key: tuple[str, int], value: tuple[SearchResult, ...]) -> None:
        with self._lock:
            self._data[key] = value
            self._data.move_to_end(key)
            while len(self._data) > self.maxsize:
                self._data.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()


class SearchEngine:
    def __init__(self, index: InvertedIndex | None = None) -> None:
        self.index = index or InvertedIndex()
        self.autocomplete_index = AutocompleteTrie()
        self.semantic_index = SemanticSearchIndex()
        self.spell_corrector = SpellCorrector()
        self._query_cache = _LRUCache(maxsize=256)
        self._parallel_workers = max(2, os.cpu_count() or 2)
        self._parallel_threshold = 8

    def add_documents(self, documents: Iterable[Document]) -> None:
        for document in documents:
            self.index.add_document(document)
            self.autocomplete_index.record_title(document.title, weight=1.0)
        self.index.finalize()
        self.semantic_index.rebuild(self.index.documents.values())
        self.spell_corrector.rebuild(self.index)
        self._query_cache.clear()

    def build(self, documents: Iterable[Document]) -> None:
        self.index = InvertedIndex()
        self.autocomplete_index = AutocompleteTrie()
        self.semantic_index = SemanticSearchIndex()
        self.spell_corrector = SpellCorrector()
        self._query_cache = _LRUCache(maxsize=256)
        self.add_documents(documents)

    def search(self, query: str, limit: int = 10) -> list[SearchResult]:
        return self.search_hybrid(query, limit=limit)

    def search_hybrid(self, query: str, limit: int = 10) -> list[SearchResult]:
        cache_key = (query.strip(), limit)
        cached_results = self._query_cache.get(cache_key)
        if cached_results is not None:
            return list(cached_results)

        plan = self._parse_query(query)
        if plan.query_terms:
            self.autocomplete_index.record(" ".join(plan.query_terms), weight=1.0)
        candidate_ids = list(self._candidate_documents(plan))
        semantic_query = self._semantic_query_text(plan)
        semantic_scores = self.semantic_index.score_candidates(semantic_query, candidate_ids)
        ranked = self._score_documents(plan, candidate_ids, semantic_scores)

        ranked.sort(key=lambda result: result.score, reverse=True)
        results = tuple(ranked[:limit])
        self._query_cache.set(cache_key, results)
        return list(results)

    def search_tf_idf(self, query: str, limit: int = 10) -> list[SearchResult]:
        return self._rank_by_strategy(query, limit=limit, strategy="tf_idf")

    def search_bm25(self, query: str, limit: int = 10) -> list[SearchResult]:
        return self._rank_by_strategy(query, limit=limit, strategy="bm25")

    def search_semantic(self, query: str, limit: int = 10) -> list[SearchResult]:
        return self._rank_by_strategy(query, limit=limit, strategy="semantic")

    def suggest_queries(self, prefix: str, limit: int = 5) -> list[AutocompleteSuggestion]:
        return self.autocomplete_index.suggest(prefix, limit=limit)

    def suggest_correction(self, word: str) -> SpellSuggestion | None:
        return self.spell_corrector.suggest(word)

    def suggest_query_corrections(self, query: str) -> list[SpellSuggestion]:
        return self.spell_corrector.suggest_for_query(query)

    def semantic_similarity(self, query: str, doc_id: int) -> float:
        return self.semantic_index.similarity(query, doc_id)

    def save(self, file_path: str | Path, compress: bool = True) -> None:
        self.index.save(file_path, compress=compress)

    @classmethod
    def load(cls, file_path: str | Path) -> "SearchEngine":
        index = InvertedIndex.load(file_path)
        engine = cls(index=index)
        engine._rebuild_derived_indexes()
        return engine

    def _candidate_documents(self, plan: QueryPlan) -> set[int]:
        if plan.root is None:
            return set(self.index.documents)
        return self._evaluate_node(plan.root)

    def _parse_query(self, query: str) -> QueryPlan:
        raw_tokens = self._tokenize_boolean_query(query)
        if not raw_tokens:
            return QueryPlan(root=None, query_terms=[], phrase_terms=[])

        tokens = self._insert_implicit_and(raw_tokens)
        parser = _QueryParser(tokens)
        root = parser.parse_expression()
        query_terms, phrase_terms = self._collect_ranking_terms(root)
        return QueryPlan(root=root, query_terms=query_terms, phrase_terms=phrase_terms)

    def _tokenize_boolean_query(self, query: str) -> list[str]:
        tokens: list[str] = []
        index = 0

        while index < len(query):
            character = query[index]
            if character.isspace():
                index += 1
                continue

            if character == '"':
                end_index = index + 1
                while end_index < len(query) and query[end_index] != '"':
                    end_index += 1
                tokens.append(query[index : min(end_index + 1, len(query))])
                index = end_index + 1 if end_index < len(query) else end_index
                continue

            end_index = index
            while end_index < len(query) and not query[end_index].isspace() and query[end_index] != '"':
                end_index += 1
            tokens.append(query[index:end_index])
            index = end_index

        return tokens

    def _insert_implicit_and(self, tokens: list[str]) -> list[str]:
        if not tokens:
            return []

        normalized: list[str] = []
        for token in tokens:
            if normalized and self._is_operand_end(normalized[-1]) and self._is_operand_start(token):
                normalized.append("AND")
            normalized.append(token)
        return normalized

    def _is_operand_start(self, token: str) -> bool:
        return token.upper() not in {"AND", "OR"}

    def _is_operand_end(self, token: str) -> bool:
        return token.upper() not in {"AND", "OR", "NOT"}

    def _evaluate_node(self, node: object) -> set[int]:
        if isinstance(node, TermNode):
            return {posting.doc_id for posting in self.index.postings_for(node.term)}

        if isinstance(node, PhraseNode):
            candidate_ids = self.index.intersect_documents(node.terms)
            return {doc_id for doc_id in candidate_ids if self.index.phrase_match(doc_id, node.terms)}

        if isinstance(node, NotNode):
            return set(self.index.documents) - self._evaluate_node(node.child)

        if isinstance(node, BinaryNode):
            left_ids = self._evaluate_node(node.left)
            right_ids = self._evaluate_node(node.right)
            if node.operator == "AND":
                return left_ids & right_ids
            if node.operator == "OR":
                return left_ids | right_ids

        return set()

    def _collect_ranking_terms(self, node: object, negated: bool = False) -> tuple[list[str], list[list[str]]]:
        if node is None:
            return [], []

        if isinstance(node, TermNode):
            return ([node.term] if not negated and node.term else []), []

        if isinstance(node, PhraseNode):
            return [], ([node.terms] if not negated and node.terms else [])

        if isinstance(node, NotNode):
            return self._collect_ranking_terms(node.child, not negated)

        if isinstance(node, BinaryNode):
            left_terms, left_phrases = self._collect_ranking_terms(node.left, negated)
            right_terms, right_phrases = self._collect_ranking_terms(node.right, negated)
            return left_terms + right_terms, left_phrases + right_phrases

        return [], []

    def _snippet(self, text: str, query_tokens: list[str], width: int = 160) -> str:
        lower_text = text.lower()
        for token in query_tokens:
            position = lower_text.find(token)
            if position != -1:
                start = max(0, position - width // 4)
                end = min(len(text), position + width)
                return text[start:end].replace("\n", " ").strip()
        return text[:width].replace("\n", " ").strip()

    def _custom_score(self, query_tokens: list[str], phrase_terms: list[list[str]], document: Document) -> float:
        bm25_score = self.index.bm25_score(query_tokens, document.doc_id) if query_tokens else 0.0
        title_tokens = preprocess_query(document.title)
        title_match_score = self._title_match_score(query_tokens, title_tokens)
        exact_phrase_score = self._exact_phrase_score(phrase_terms, document)
        field_score = self._field_score(query_tokens, title_tokens)
        recency_score = self._recency_score(document)

        return bm25_score + (2.0 * title_match_score) + (1.5 * exact_phrase_score) + field_score + (0.5 * recency_score)

    def _title_match_score(self, query_tokens: list[str], title_tokens: list[str]) -> float:
        if not query_tokens or not title_tokens:
            return 0.0

        query_terms = set(query_tokens)
        title_terms = set(title_tokens)
        overlap = len(query_terms & title_terms)
        return overlap / len(query_terms)

    def _exact_phrase_score(self, phrase_terms: list[list[str]], document: Document) -> float:
        if not phrase_terms:
            return 0.0

        title_tokens = preprocess_query(document.title)
        text_tokens = preprocess_query(document.text)
        matches = 0

        for phrase_tokens in phrase_terms:
            if len(phrase_tokens) < 2:
                continue
            if self._contains_consecutive_phrase(title_tokens, phrase_tokens):
                matches += 1
                continue
            if self._contains_consecutive_phrase(text_tokens, phrase_tokens):
                matches += 1

        return float(matches)

    def _field_score(self, query_tokens: list[str], title_tokens: list[str]) -> float:
        if not query_tokens:
            return 0.0

        query_terms = set(query_tokens)
        title_terms = set(title_tokens)
        title_overlap = len(query_terms & title_terms)
        return 0.25 * title_overlap

    def _recency_score(self, document: Document) -> float:
        published_at = getattr(document, "published_at", None)
        if published_at:
            parsed = self._parse_datetime(published_at)
            if parsed is not None:
                return self._normalized_recency(parsed)

        total_documents = self.index.document_count()
        if total_documents <= 1:
            return 0.0
        return document.doc_id / (total_documents - 1)

    def _parse_datetime(self, value: str) -> datetime | None:
        text = value.strip()
        if not text:
            return None

        candidates = (
            text,
            text.replace("Z", "+00:00"),
        )

        for candidate in candidates:
            try:
                parsed = datetime.fromisoformat(candidate)
                if parsed.tzinfo is None:
                    return parsed.replace(tzinfo=timezone.utc)
                return parsed.astimezone(timezone.utc)
            except ValueError:
                continue

        return None

    def _normalized_recency(self, published_at: datetime) -> float:
        now = datetime.now(timezone.utc)
        age_seconds = max((now - published_at).total_seconds(), 0.0)
        half_life_seconds = 365.0 * 24.0 * 60.0 * 60.0
        return 1.0 / (1.0 + (age_seconds / half_life_seconds))

    def _semantic_query_text(self, plan: QueryPlan) -> str:
        semantic_parts: list[str] = []
        semantic_parts.extend(plan.query_terms)
        for phrase_tokens in plan.phrase_terms:
            if phrase_tokens:
                semantic_parts.append(" ".join(phrase_tokens))
        return " ".join(semantic_parts).strip()

    def _rebuild_derived_indexes(self) -> None:
        self.autocomplete_index = AutocompleteTrie()
        for document in self.index.documents.values():
            self.autocomplete_index.record_title(document.title, weight=1.0)

        self.semantic_index = SemanticSearchIndex()
        self.semantic_index.rebuild(self.index.documents.values())

        self.spell_corrector = SpellCorrector()
        self.spell_corrector.rebuild(self.index)
        self._query_cache.clear()

    def _score_documents(
        self,
        plan: QueryPlan,
        candidate_ids: list[int],
        semantic_scores: dict[int, float],
    ) -> list[SearchResult]:
        if not candidate_ids:
            return []

        if len(candidate_ids) < self._parallel_threshold or self._parallel_workers < 2:
            return [self._score_document(doc_id, plan, semantic_scores) for doc_id in candidate_ids]

        with ThreadPoolExecutor(max_workers=self._parallel_workers) as executor:
            results = executor.map(lambda doc_id: self._score_document(doc_id, plan, semantic_scores), candidate_ids)
            return [result for result in results if result is not None]

    def _score_document(
        self,
        doc_id: int,
        plan: QueryPlan,
        semantic_scores: dict[int, float],
    ) -> SearchResult:
        document = self.index.documents[doc_id]
        text_score = self._custom_score(plan.query_terms, plan.phrase_terms, document)
        semantic_score = semantic_scores.get(doc_id, 0.0)
        score = (0.7 * text_score) + (0.3 * semantic_score)
        return SearchResult(
            doc_id=doc_id,
            score=score,
            title=document.title,
            snippet=self._snippet(document.text, plan.query_terms),
        )

    def _rank_by_strategy(self, query: str, limit: int, strategy: str) -> list[SearchResult]:
        plan = self._parse_query(query)
        candidate_ids = list(self._candidate_documents(plan))
        if not candidate_ids:
            return []

        semantic_scores = self.semantic_index.score_candidates(self._semantic_query_text(plan), candidate_ids)
        scored_results = [self._score_document_strategy(doc_id, plan, semantic_scores, strategy) for doc_id in candidate_ids]
        scored_results.sort(key=lambda result: result.score, reverse=True)
        return scored_results[:limit]

    def _score_document_strategy(
        self,
        doc_id: int,
        plan: QueryPlan,
        semantic_scores: dict[int, float],
        strategy: str,
    ) -> SearchResult:
        document = self.index.documents[doc_id]

        if strategy == "tf_idf":
            score = self.index.tf_idf_score(plan.query_terms, doc_id)
        elif strategy == "bm25":
            score = self.index.bm25_score(plan.query_terms, doc_id)
        elif strategy == "semantic":
            score = semantic_scores.get(doc_id, 0.0)
        else:
            score = self._custom_score(plan.query_terms, plan.phrase_terms, document)

        return SearchResult(
            doc_id=doc_id,
            score=score,
            title=document.title,
            snippet=self._snippet(document.text, plan.query_terms),
        )

    def _contains_consecutive_phrase(self, tokens: list[str], phrase_tokens: list[str]) -> bool:
        if len(phrase_tokens) > len(tokens):
            return False

        window = len(phrase_tokens)
        for start_index in range(0, len(tokens) - window + 1):
            if tokens[start_index : start_index + window] == phrase_tokens:
                return True
        return False


class _QueryParser:
    def __init__(self, tokens: list[str]) -> None:
        self.tokens = tokens
        self.position = 0

    def parse_expression(self) -> object | None:
        if not self.tokens:
            return None
        return self._parse_or()

    def _parse_or(self) -> object:
        node = self._parse_and()
        while self._peek_upper() == "OR":
            self._advance()
            right = self._parse_and()
            node = BinaryNode("OR", node, right)
        return node

    def _parse_and(self) -> object:
        node = self._parse_not()
        while self._peek_upper() == "AND":
            self._advance()
            right = self._parse_not()
            node = BinaryNode("AND", node, right)
        return node

    def _parse_not(self) -> object:
        if self._peek_upper() == "NOT":
            self._advance()
            return NotNode(self._parse_not())
        return self._parse_primary()

    def _parse_primary(self) -> object:
        token = self._advance()
        if token.startswith('"') and token.endswith('"') and len(token) >= 2:
            phrase_terms = preprocess_query(token[1:-1])
            return PhraseNode(phrase_terms)

        normalized_terms = preprocess_query(token)
        if not normalized_terms:
            return TermNode("")
        if len(normalized_terms) == 1:
            return TermNode(normalized_terms[0])

        node: object = TermNode(normalized_terms[0])
        for term in normalized_terms[1:]:
            node = BinaryNode("AND", node, TermNode(term))
        return node

    def _peek_upper(self) -> str:
        if self.position >= len(self.tokens):
            return ""
        return self.tokens[self.position].upper()

    def _advance(self) -> str:
        if self.position >= len(self.tokens):
            return ""
        token = self.tokens[self.position]
        self.position += 1
        return token
