"""Concept coverage package exports."""

from src.module1.concept_coverage.concept_coverage import (
    add_concept_coverage_columns,
    build_concept_predictor,
    choose_model_answer_column,
    choose_student_answer_column,
    drop_source_model_answer_columns,
    infer_model_answers,
    split_keyword_concepts,
    summarize_concept_predictions,
)
from src.module1.concept_coverage.concepts_reference import split_marking_scheme_concepts
from src.module1.preprocessing.preprocessing import clean_text


def parse_keywords(raw_keywords) -> list[str]:
    """Team-facing helper backed by Cleanstream keyword parsing."""
    return split_keyword_concepts(raw_keywords)


def compute_concept_coverage(student_answer: str, concepts: list[str]) -> dict:
    """Lightweight compatibility helper for concept coverage."""
    if not concepts:
        return {
            "concepts_present": [],
            "concepts_missing": [],
            "concept_coverage_ratio": 0.0,
        }

    answer_text = clean_text(student_answer)
    present: list[str] = []
    missing: list[str] = []
    for concept in concepts:
        concept_text = clean_text(concept)
        concept_tokens = [token for token in concept_text.split() if len(token) > 2]
        if concept_text and (
            concept_text in answer_text
            or any(token in answer_text.split() for token in concept_tokens)
        ):
            present.append(concept)
        else:
            missing.append(concept)

    return {
        "concepts_present": present,
        "concepts_missing": missing,
        "concept_coverage_ratio": round(len(present) / len(concepts), 4),
    }


def get_concepts_for_prediction(question: str, scheme: str, evaluation_criteria: str) -> list[str]:
    """Compatibility helper that derives concepts from the marking scheme."""
    concepts = split_marking_scheme_concepts(scheme)
    return concepts or split_keyword_concepts(evaluation_criteria) or split_keyword_concepts(question)

__all__ = [
    "add_concept_coverage_columns",
    "build_concept_predictor",
    "choose_model_answer_column",
    "choose_student_answer_column",
    "compute_concept_coverage",
    "drop_source_model_answer_columns",
    "get_concepts_for_prediction",
    "infer_model_answers",
    "parse_keywords",
    "summarize_concept_predictions",
]

