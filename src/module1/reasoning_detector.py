"""Backward-compatible reasoning detector backed by Cleanstream rules."""

from __future__ import annotations

from src.module1.reasoning.reasoning import (
    REASONING_CONNECTIVES as CAUSAL_MARKERS,
    assess_reasoning,
    calculate_reasoning_marker_stats,
)
from src.module1.preprocessing.preprocessing import clean_text


def count_markers(text: str, markers: list[str]) -> int:
    cleaned = clean_text(text)
    return sum(1 for marker in markers if marker in cleaned)


def detect_reasoning_steps(text: str) -> list[str]:
    cleaned = clean_text(text)
    if not cleaned:
        return []
    sentences = [part.strip() for part in cleaned.split(".") if part.strip()]
    return [
        sentence
        for sentence in sentences
        if calculate_reasoning_marker_stats(sentence)["reasoning_connective_count"] > 0
    ]


def evaluate_reasoning(student_answer: str, question: str) -> dict:
    result = assess_reasoning(
        student_answer,
        question,
        backend="rule-based",
        reasoning_required=True,
    )
    return {
        "reasoning_score": result["reasoning_quality_score"],
        "reasoning_quality": str(result["reasoning_quality"]).upper(),
        "reasoning_steps": detect_reasoning_steps(student_answer),
    }
