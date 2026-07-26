"""Backward-compatible grammar/spelling checker backed by Cleanstream language quality."""

from __future__ import annotations

from src.module1.language_quality.language_quality import analyze_language_quality
from src.module1.preprocessing.preprocessing import tokenize_text


def analyze_grammar_spelling(text: str) -> dict:
    result = analyze_language_quality(text, backend="simple")
    word_count = max(1, len(tokenize_text(text)))
    grammar_score = max(0.0, 1.0 - (int(result["grammar_error_count"]) / word_count))
    spelling_score = max(0.0, 1.0 - (int(result["spelling_error_count"]) / word_count))
    return {
        "grammar_score": round(grammar_score, 4),
        "spelling_score": round(spelling_score, 4),
        "total_errors": int(result["language_error_count"]),
    }
