from __future__ import annotations

from dataclasses import dataclass

from .index import InvertedIndex
from .tokenizer import preprocess_query


@dataclass(slots=True)
class SpellSuggestion:
    input_word: str
    suggested_word: str
    distance: int
    frequency: int


class SpellCorrector:
    def __init__(self) -> None:
        self._vocabulary: dict[str, int] = {}

    def rebuild(self, index: InvertedIndex) -> None:
        self._vocabulary = index.vocabulary_frequencies()

    def add_terms(self, terms: dict[str, int]) -> None:
        for term, frequency in terms.items():
            self._vocabulary[term] = self._vocabulary.get(term, 0) + frequency

    def suggest(self, word: str) -> SpellSuggestion | None:
        normalized = self._normalize(word)
        if not normalized or not self._vocabulary:
            return None

        best_term = ""
        best_distance = 10**9
        best_frequency = -1

        for term, frequency in self._vocabulary.items():
            distance = self._levenshtein_distance(normalized, term)
            if distance < best_distance:
                best_term = term
                best_distance = distance
                best_frequency = frequency
                continue

            if distance == best_distance:
                if frequency > best_frequency or (frequency == best_frequency and term < best_term):
                    best_term = term
                    best_frequency = frequency

        if not best_term:
            return None

        return SpellSuggestion(
            input_word=word,
            suggested_word=best_term,
            distance=best_distance,
            frequency=best_frequency,
        )

    def suggest_for_query(self, query: str) -> list[SpellSuggestion]:
        suggestions: list[SpellSuggestion] = []
        for token in preprocess_query(query):
            suggestion = self.suggest(token)
            if suggestion is not None:
                suggestions.append(suggestion)
        return suggestions

    def _normalize(self, word: str) -> str:
        tokens = preprocess_query(word)
        if not tokens:
            return ""
        return tokens[0]

    def _levenshtein_distance(self, left: str, right: str) -> int:
        if left == right:
            return 0
        if not left:
            return len(right)
        if not right:
            return len(left)

        previous_row = list(range(len(right) + 1))
        for i, left_char in enumerate(left, start=1):
            current_row = [i]
            for j, right_char in enumerate(right, start=1):
                insertion = current_row[j - 1] + 1
                deletion = previous_row[j] + 1
                substitution = previous_row[j - 1] + (left_char != right_char)
                current_row.append(min(insertion, deletion, substitution))
            previous_row = current_row

        return previous_row[-1]
