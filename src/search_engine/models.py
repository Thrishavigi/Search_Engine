from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class Document:
    doc_id: int
    title: str
    text: str
    label: str | None = None
    published_at: str | None = None


@dataclass(slots=True)
class SearchResult:
    doc_id: int
    score: float
    title: str
    snippet: str
