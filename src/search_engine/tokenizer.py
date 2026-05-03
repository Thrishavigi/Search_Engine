from __future__ import annotations

from collections import Counter
from typing import Iterable

STOP_WORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "but",
    "by",
    "for",
    "from",
    "has",
    "he",
    "in",
    "is",
    "it",
    "its",
    "of",
    "on",
    "that",
    "the",
    "to",
    "was",
    "were",
    "will",
    "with",
    "you",
}

IRREGULAR_LEMMAS = {
    "am": "be",
    "are": "be",
    "is": "be",
    "was": "be",
    "were": "be",
    "been": "be",
    "being": "be",
    "has": "have",
    "have": "have",
    "had": "have",
    "does": "do",
    "do": "do",
    "did": "do",
    "done": "do",
    "goes": "go",
    "went": "go",
    "gone": "go",
    "children": "child",
    "men": "man",
    "women": "woman",
    "mice": "mouse",
    "geese": "goose",
    "feet": "foot",
    "teeth": "tooth",
    "people": "person",
    "better": "good",
    "best": "good",
    "worse": "bad",
    "worst": "bad",
}


def tokenize(text: str) -> list[str]:
    tokens = []
    current = []

    for character in text.lower():
        if character.isalnum():
            current.append(character)
            continue

        if current:
            token = "".join(current)
            normalized = normalize_token(token)
            if normalized:
                tokens.append(normalized)
            current.clear()

    if current:
        token = "".join(current)
        normalized = normalize_token(token)
        if normalized:
            tokens.append(normalized)

    return tokens


def normalize_token(token: str) -> str:
    token = token.strip().lower()
    if not token or token in STOP_WORDS:
        return ""

    token = lemmatize_token(token)
    token = stem_token(token)

    if token in STOP_WORDS:
        return ""
    return token


def preprocess_text(text: str) -> list[str]:
    return tokenize(text)


def preprocess_query(text: str) -> list[str]:
    return tokenize(text)


def lemmatize_token(token: str) -> str:
    if token in IRREGULAR_LEMMAS:
        return IRREGULAR_LEMMAS[token]

    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"

    if len(token) > 4 and token.endswith("ves"):
        if token[-4] in {"f", "l"}:
            return token[:-3] + "f"
        return token[:-3] + "fe"

    if len(token) > 4 and token.endswith("men"):
        return token[:-3] + "man"

    if len(token) > 3 and token.endswith("ses"):
        return token[:-2]

    if len(token) > 3 and token.endswith("es") and token[-3] in {"s", "x", "z", "o", "h"}:
        return token[:-2]

    if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]

    if len(token) > 4 and token.endswith("ing"):
        root = token[:-3]
        if len(root) > 2 and root[-1] == root[-2]:
            root = root[:-1]
        if root.endswith("ie"):
            return root[:-2] + "y"
        return root

    if len(token) > 3 and token.endswith("ed"):
        root = token[:-2]
        if len(root) > 2 and root[-1] == root[-2]:
            root = root[:-1]
        if root.endswith("i"):
            return root[:-1] + "y"
        return root

    return token


def stem_token(token: str) -> str:
    if len(token) <= 3:
        return token

    suffix_rules = (
        ("ization", "ize"),
        ("ational", "ate"),
        ("fulness", "ful"),
        ("ousness", "ous"),
        ("iveness", "ive"),
        ("tional", "tion"),
        ("biliti", "ble"),
        ("lessli", "less"),
        ("entli", "ent"),
        ("ation", "ate"),
        ("alism", "al"),
        ("aliti", "al"),
        ("ousli", "ous"),
        ("iviti", "ive"),
        ("fulli", "ful"),
        ("enci", "ence"),
        ("anci", "ance"),
        ("abli", "able"),
        ("izer", "ize"),
        ("ator", "ate"),
        ("alli", "al"),
        ("bli", "ble"),
        ("ogi", "og"),
        ("ing", ""),
        ("edly", ""),
        ("edly", ""),
        ("edly", ""),
        ("edly", ""),
        ("edly", ""),
        ("ed", ""),
        ("ly", ""),
        ("ment", ""),
        ("ness", ""),
        ("able", ""),
        ("ible", ""),
        ("tion", ""),
        ("sion", ""),
        ("ance", ""),
        ("ence", ""),
        ("ship", ""),
        ("ism", ""),
        ("ist", ""),
        ("ity", ""),
        ("ous", ""),
        ("ive", ""),
        ("ize", ""),
        ("er", ""),
        ("est", ""),
        ("al", ""),
    )

    for suffix, replacement in suffix_rules:
        if token.endswith(suffix) and len(token) > len(suffix) + 1:
            root = token[: -len(suffix)] + replacement
            if root.endswith(("at", "bl", "iz")) and replacement == "":
                return root + "e"
            return root

    if token.endswith("y") and len(token) > 3 and token[-2] not in "aeiou":
        return token[:-1] + "i"

    return token


def term_frequencies(tokens: Iterable[str]) -> Counter[str]:
    return Counter(tokens)
