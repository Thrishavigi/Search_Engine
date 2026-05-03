from __future__ import annotations

from datasets import load_dataset

from .models import Document


AG_NEWS_LABELS = ["World", "Sports", "Business", "Sci/Tech"]


def load_ag_news_documents(limit: int = 100_000, split: str = "train") -> list[Document]:
    dataset = load_dataset("ag_news", split=split)
    documents: list[Document] = []

    for doc_id, row in enumerate(dataset):
        if doc_id >= limit:
            break
        label_index = int(row["label"])
        label = AG_NEWS_LABELS[label_index] if 0 <= label_index < len(AG_NEWS_LABELS) else None
        title = row["text"].split(". ", 1)[0].strip()
        text = row["text"].strip()
        published_at = _extract_publication_date(row)
        documents.append(Document(doc_id=doc_id, title=title, text=text, label=label, published_at=published_at))

    return documents


def _extract_publication_date(row: dict) -> str | None:
    for key in ("published_at", "date", "publication_date", "published", "created_at", "timestamp"):
        value = row.get(key)
        if value:
            return str(value)
    return None
