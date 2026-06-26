"""
partial_credit.py
Component 2.4 — Partial Credit Allocation Engine (Rule-Based)
Breaks the final score into per-criterion marks based on evaluation_criteria weights
and Module 1 + Module 2 intermediate outputs.
"""
from loguru import logger
from src.utils.data_loader import parse_evaluation_criteria

QUALITY_SCORE_MAP = {
    "NO_RESPONSE": 0.0,
    "VERY_LIMITED": 0.15,
    "BASIC": 0.45,
    "GOOD": 0.75,
    "EXCELLENT": 1.0,
}


def allocate_partial_credit(
    module1_output: dict,
    weight_output: dict,
    difficulty_output: dict,
    quality_output: dict,
    evaluation_criteria_raw,
) -> dict:
    """
    Rule-based partial credit allocation.

    Returns per-criterion marks, normalized_score (0-5), scaled_score (0-total_marks).
    """
    criteria = parse_evaluation_criteria(evaluation_criteria_raw)
    total_marks = criteria.get("total_marks", 10)

    # Retrieve analysis features
    sem = module1_output.get("semantic_similarity_score", 0)
    coverage = module1_output.get("concept_coverage_ratio", 0)
    reasoning = module1_output.get("reasoning_score", 0)
    contradiction = module1_output.get("contradiction_score", 0)
    grammar = module1_output.get("grammar_score", 0)

    quality_label = quality_output.get("predicted_quality", "BASIC")
    quality_ratio = QUALITY_SCORE_MAP.get(quality_label, 0.45)

    diff_score = difficulty_output.get("difficulty_adjusted_score", 2.5)
    weight_score = weight_output.get("weight_predicted_score", 2.5)

    # ---- Per-criterion marks (0-1 per weight unit) ----
    concept_marks = round(coverage * criteria["concept_marks_weight"], 4)
    reasoning_marks = round(reasoning * criteria["reasoning_marks_weight"], 4)
    explanation_marks = round(quality_ratio * criteria["explanation_depth_weight"], 4)
    organization_marks = round(grammar * criteria["organization_weight"], 4)
    relevance_marks = round(sem * criteria["relevance_weight"], 4)

    max_completeness = criteria["completeness_weight"]
    completeness_ratio = (coverage + sem) / 2
    completeness_marks = round(completeness_ratio * max_completeness, 4)

    # ---- Contradiction penalty ----
    penalty_marks = 0.0
    if module1_output.get("contradiction_status") == "MAJOR":
        penalty_marks = criteria["contradiction_penalty"]
    elif module1_output.get("contradiction_status") == "MINOR":
        penalty_marks = criteria["contradiction_penalty"] * 0.5
    penalty_marks = round(penalty_marks, 4)

    raw_total = (
        concept_marks
        + reasoning_marks
        + explanation_marks
        + organization_marks
        + relevance_marks
        + completeness_marks
        + penalty_marks
    )

    # Blend with learned model scores
    max_raw = (
        criteria["concept_marks_weight"]
        + criteria["reasoning_marks_weight"]
        + criteria["explanation_depth_weight"]
        + criteria["organization_weight"]
        + criteria["relevance_weight"]
        + criteria["completeness_weight"]
    )
    rule_score_5 = (raw_total / max_raw) * 5 if max_raw > 0 else 0

    # Ensemble: blend rule-based + ML model scores
    normalized_score = round(0.5 * rule_score_5 + 0.3 * weight_score + 0.2 * diff_score, 4)
    normalized_score = max(0.0, min(5.0, normalized_score))

    # Scale to total_marks
    scaled_score = round((normalized_score / 5.0) * total_marks, 4)

    return {
        "concept_marks": concept_marks,
        "reasoning_marks": reasoning_marks,
        "explanation_marks": explanation_marks,
        "organization_marks": organization_marks,
        "relevance_marks": relevance_marks,
        "completeness_marks": completeness_marks,
        "penalty_marks": penalty_marks,
        "normalized_score": normalized_score,
        "scaled_score": scaled_score,
        "total_marks": total_marks,
        "score_display": f"{scaled_score} / {total_marks}",
    }
