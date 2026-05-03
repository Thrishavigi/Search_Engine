from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

_SURFACE_TOKEN_PATTERN = re.compile(r"[^a-z0-9]+")


@dataclass(slots=True)
class AutocompleteSuggestion:
    text: str
    frequency: float


class _TrieNode:
    __slots__ = ("children", "frequency", "is_terminal")

    def __init__(self) -> None:
        self.children: dict[str, _TrieNode] = {}
        self.frequency: float = 0.0
        self.is_terminal: bool = False


class AutocompleteTrie:
    def __init__(self) -> None:
        self.root = _TrieNode()

    def record(self, text: str, weight: float = 1.0) -> None:
        normalized = self._normalize(text)
        if not normalized:
            return

        node = self.root
        for character in normalized:
            node = node.children.setdefault(character, _TrieNode())
        node.is_terminal = True
        node.frequency += weight

    def record_title(self, title: str, weight: float = 1.0, max_prefix_length: int = 3) -> None:
        tokens = self._normalize(title).split()
        if not tokens:
            return

        prefix_limit = min(len(tokens), max_prefix_length)
        for length in range(1, prefix_limit + 1):
            prefix = " ".join(tokens[:length])
            prefix_weight = weight * (1.0 + (prefix_limit - length) * 0.25)
            self.record(prefix, weight=prefix_weight)

        self.record(" ".join(tokens), weight=weight)

    def extend(self, texts: Iterable[str], weight: float = 1.0) -> None:
        for text in texts:
            self.record(text, weight=weight)

    def suggest(self, prefix: str, limit: int = 5) -> list[AutocompleteSuggestion]:
        normalized_prefix = self._normalize(prefix)
        if not normalized_prefix:
            return []

        node = self.root
        for character in normalized_prefix:
            child = node.children.get(character)
            if child is None:
                return []
            node = child

        suggestions: list[AutocompleteSuggestion] = []
        self._collect(node, normalized_prefix, suggestions)
        suggestions.sort(key=lambda suggestion: (-suggestion.frequency, suggestion.text))
        return suggestions[:limit]

    def _collect(self, node: _TrieNode, prefix: str, suggestions: list[AutocompleteSuggestion]) -> None:
        if node.is_terminal:
            suggestions.append(AutocompleteSuggestion(prefix.strip(), node.frequency))

        for character, child in node.children.items():
            self._collect(child, prefix + character, suggestions)

    def _normalize(self, text: str) -> str:
        lowered = text.lower().strip()
        normalized = _SURFACE_TOKEN_PATTERN.sub(" ", lowered)
        return " ".join(normalized.split())
