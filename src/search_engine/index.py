from __future__ import annotations

import gzip
from collections import defaultdict
from dataclasses import dataclass
from math import log
from pathlib import Path
import pickle
from typing import DefaultDict

from .models import Document
from .tokenizer import term_frequencies, tokenize


@dataclass(slots=True)
class Posting:
    doc_id: int
    frequency: int


class InvertedIndex:
    STORAGE_VERSION = 1

    def __init__(self) -> None:
        self.documents: dict[int, Document] = {}
        self.postings: DefaultDict[str, list[Posting]] = defaultdict(list)
        self.document_lengths: dict[int, int] = {}
        self.term_document_frequency: dict[str, int] = {}
        self.average_document_length: float = 0.0
        self._doc_term_frequencies: dict[int, dict[str, int]] = {}
        self.positions: DefaultDict[str, dict[int, list[int]]] = defaultdict(dict)

    def add_document(self, document: Document) -> None:
        tokens = tokenize(f"{document.title} {document.text}")
        if not tokens:
            return

        self.documents[document.doc_id] = document
        self.document_lengths[document.doc_id] = len(tokens)
        frequencies = term_frequencies(tokens)
        self._doc_term_frequencies[document.doc_id] = dict(frequencies)

        positions_by_term: dict[str, list[int]] = defaultdict(list)
        for position, token in enumerate(tokens):
            positions_by_term[token].append(position)

        for term, frequency in frequencies.items():
            self.postings[term].append(Posting(document.doc_id, frequency))
            self.positions[term][document.doc_id] = positions_by_term[term]

    def finalize(self) -> None:
        total_length = sum(self.document_lengths.values())
        document_count = len(self.documents)
        self.average_document_length = total_length / document_count if document_count else 0.0
        self.term_document_frequency = {term: len(postings) for term, postings in self.postings.items()}

    def document_frequency(self, term: str) -> int:
        return self.term_document_frequency.get(term, 0)

    def document_count(self) -> int:
        return len(self.documents)

    def term_frequency(self, doc_id: int, term: str) -> int:
        return self._doc_term_frequencies.get(doc_id, {}).get(term, 0)

    def bm25_score(self, query_tokens: list[str], doc_id: int, k1: float = 1.5, b: float = 0.75) -> float:
        if doc_id not in self._doc_term_frequencies:
            return 0.0

        score = 0.0
        document_count = len(self.documents)
        document_length = self.document_lengths.get(doc_id, 0)
        term_counts = self._doc_term_frequencies[doc_id]

        for term in query_tokens:
            df = self.document_frequency(term)
            if df == 0:
                continue

            tf = term_counts.get(term, 0)
            if tf == 0:
                continue

            idf = log((document_count - df + 0.5) / (df + 0.5) + 1.0)
            denominator = tf + k1 * (1 - b + b * (document_length / self.average_document_length if self.average_document_length else 0.0))
            score += idf * (tf * (k1 + 1)) / denominator

        return score

    def tf_idf_score(self, query_tokens: list[str], doc_id: int) -> float:
        if doc_id not in self._doc_term_frequencies:
            return 0.0

        score = 0.0
        document_count = self.document_count()
        term_counts = self._doc_term_frequencies[doc_id]

        for term in query_tokens:
            tf = term_counts.get(term, 0)
            if tf == 0:
                continue

            df = self.document_frequency(term)
            if df == 0:
                continue

            idf = log(document_count / df)
            score += tf * idf

        return score

    def phrase_match(self, doc_id: int, phrase_tokens: list[str]) -> bool:
        if not phrase_tokens:
            return False

        term_positions: list[set[int]] = []
        for term in phrase_tokens:
            positions = self.positions.get(term, {}).get(doc_id)
            if not positions:
                return False
            term_positions.append(set(positions))

        for start_position in term_positions[0]:
            if all((start_position + offset) in term_positions[offset] for offset in range(1, len(phrase_tokens))):
                return True
        return False

    def intersect_documents(self, terms: list[str]) -> set[int]:
        if not terms:
            return set()

        document_sets = []
        for term in terms:
            document_sets.append({posting.doc_id for posting in self.postings.get(term, [])})
        if not document_sets:
            return set()
        return set.intersection(*document_sets)

    def postings_for(self, term: str) -> list[Posting]:
        return self.postings.get(term, [])

    def vocabulary(self) -> list[str]:
        return list(self.postings.keys())

    def vocabulary_frequencies(self) -> dict[str, int]:
        return {term: sum(posting.frequency for posting in postings) for term, postings in self.postings.items()}

    def save(self, file_path: str | Path, compress: bool = True) -> None:
        state = self._export_state()
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        if compress:
            with gzip.open(path, "wb") as file_handle:
                pickle.dump(state, file_handle, protocol=pickle.HIGHEST_PROTOCOL)
            return

        with path.open("wb") as file_handle:
            pickle.dump(state, file_handle, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, file_path: str | Path) -> "InvertedIndex":
        path = Path(file_path)
        try:
            with gzip.open(path, "rb") as file_handle:
                state = pickle.load(file_handle)
        except OSError:
            with path.open("rb") as file_handle:
                state = pickle.load(file_handle)

        index = cls()
        index._import_state(state)
        return index

    def _export_state(self) -> dict:
        return {
            "version": self.STORAGE_VERSION,
            "documents": self.documents,
            "postings": {term: [(posting.doc_id, posting.frequency) for posting in postings] for term, postings in self.postings.items()},
            "document_lengths": self.document_lengths,
            "term_document_frequency": self.term_document_frequency,
            "average_document_length": self.average_document_length,
            "doc_term_frequencies": self._doc_term_frequencies,
            "positions": {term: dict(doc_positions) for term, doc_positions in self.positions.items()},
        }

    def _import_state(self, state: dict) -> None:
        if state.get("version") != self.STORAGE_VERSION:
            raise ValueError("Unsupported index storage version")

        self.documents = state.get("documents", {})
        self.postings = defaultdict(list)
        for term, posting_rows in state.get("postings", {}).items():
            self.postings[term] = [Posting(doc_id=doc_id, frequency=frequency) for doc_id, frequency in posting_rows]

        self.document_lengths = state.get("document_lengths", {})
        self.term_document_frequency = state.get("term_document_frequency", {})
        self.average_document_length = state.get("average_document_length", 0.0)
        self._doc_term_frequencies = state.get("doc_term_frequencies", {})

        self.positions = defaultdict(dict)
        for term, doc_positions in state.get("positions", {}).items():
            self.positions[term] = dict(doc_positions)
