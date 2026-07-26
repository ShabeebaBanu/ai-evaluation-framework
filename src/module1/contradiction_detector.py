"""Backward-compatible contradiction detector backed by Cleanstream checks."""

from __future__ import annotations

from src.module1.reasoning.reasoning import detect_contradictions as cleanstream_detect


def detect_contradictions(student_answer: str, scheme: str, threshold: float = 0.6) -> dict:
    result = cleanstream_detect(
        student_answer,
        "What is the concept?",
        backend="rule-based",
        model_answer=scheme,
    )
    detected = bool(result["contradiction_detected"])
    score = float(result["contradiction_score"])
    if detected and score >= 0.75:
        status = "MAJOR"
    elif detected:
        status = "MINOR"
    else:
        status = "NONE"
    details = []
    if result["contradiction_detail"]:
        details.append(
            {
                "type": result["contradiction_question_scope"],
                "detail": result["contradiction_detail"],
                "score": score,
            }
        )
    return {
        "contradiction_score": score,
        "contradiction_status": status,
        "contradiction_details": details,
    }
