"""Backward-compatible preprocessing exports backed by Cleanstream preprocessing."""

from __future__ import annotations

from src.module1.preprocessing.preprocessing import clean_text as _clean_text
from src.module1.preprocessing.preprocessing import tokenize_text


STOP_WORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "to",
    "with",
}


def get_nlp() -> None:
    """Team-facing placeholder for code that expects an NLP object."""
    return None


def clean_text(text: str) -> str:
    """Legacy text cleaning wrapper used by older module tests."""
    return _clean_text(text).replace("$", "").strip()


def tokenize_and_lemmatize(text: str) -> list[str]:
    """Return simple normalized non-stopword tokens."""
    return [token for token in tokenize_text(text) if token not in STOP_WORDS]


def preprocess(text: str) -> dict:
    tokens = tokenize_and_lemmatize(text)
    return {
        "cleaned_text": clean_text(text),
        "tokens": tokens,
        "token_count": len(tokens),
    }
