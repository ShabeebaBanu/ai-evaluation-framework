"""
reasoning_detector.py
Detect reasoning quality in student answers using heuristics + NLP.
Looks for causal connectives, logical structure, and explanation depth.
"""
import re
import spacy
from src.module1.preprocessor import get_nlp

# Reasoning indicator phrases
CAUSAL_MARKERS = [
    "because", "therefore", "thus", "hence", "consequently", "as a result",
    "due to", "leads to", "causes", "results in", "this shows", "which means",
    "it follows that", "since", "as", "so that", "in order to", "given that",
]
CONTRAST_MARKERS = ["however", "although", "whereas", "on the other hand", "but", "yet", "despite"]
EXAMPLE_MARKERS = ["for example", "for instance", "such as", "e.g.", "i.e.", "namely"]


def count_markers(text: str, markers: list[str]) -> int:
    text_lower = text.lower()
    return sum(1 for m in markers if m in text_lower)


def detect_reasoning_steps(text: str) -> list[str]:
    """Extract candidate reasoning steps (sentences containing causal markers)."""
    nlp = get_nlp()
    doc = nlp(text)
    steps = []
    for sent in doc.sents:
        sent_text = sent.text.lower()
        if any(marker in sent_text for marker in CAUSAL_MARKERS):
            steps.append(sent.text.strip())
    return steps


def evaluate_reasoning(student_answer: str, question: str) -> dict:
    """
    Score the reasoning quality of a student answer.

    Returns:
        reasoning_score   (float 0-1)
        reasoning_quality (str: POOR | BASIC | GOOD | STRONG)
        reasoning_steps   (list[str])
    """
    if not student_answer:
        return {"reasoning_score": 0.0, "reasoning_quality": "POOR", "reasoning_steps": []}

    causal_count = count_markers(student_answer, CAUSAL_MARKERS)
    contrast_count = count_markers(student_answer, CONTRAST_MARKERS)
    example_count = count_markers(student_answer, EXAMPLE_MARKERS)
    reasoning_steps = detect_reasoning_steps(student_answer)

    # Sentence count (depth)
    nlp = get_nlp()
    doc = nlp(student_answer)
    sentence_count = len(list(doc.sents))

    # Composite score (weighted)
    raw_score = (
        causal_count * 0.4
        + contrast_count * 0.2
        + example_count * 0.2
        + len(reasoning_steps) * 0.2
    )
    # Normalise against sentence count to avoid rewarding verbosity alone
    normalised = min(1.0, raw_score / max(sentence_count, 1))

    if normalised >= 0.7:
        quality = "STRONG"
    elif normalised >= 0.45:
        quality = "GOOD"
    elif normalised >= 0.2:
        quality = "BASIC"
    else:
        quality = "POOR"

    return {
        "reasoning_score": round(normalised, 4),
        "reasoning_quality": quality,
        "reasoning_steps": reasoning_steps,
    }
