"""
analyzer.py
Module 1 entry point: orchestrates all NLU and reasoning analysis sub-components.
"""
from loguru import logger
from src.module1.preprocessor import preprocess
from src.module1.grammar_checker import analyze_grammar_spelling
from src.module1.semantic_similarity import compute_semantic_similarity
from src.module1.concept_coverage import (
    compute_concept_coverage,
    parse_keywords,
    get_concepts_for_prediction,
)
from src.module1.reasoning_detector import evaluate_reasoning
from src.module1.contradiction_detector import detect_contradictions


def analyze(
    question: str,
    student_answer: str,
    scheme: str,
    evaluation_criteria: str = "",
    difficulty_level: str = "MEDIUM",
    keywords=None,          # provided during training; None during prediction
    training_mode: bool = False,
) -> dict:
    """
    Full Module 1 analysis.

    Args:
        question:            The exam question.
        student_answer:      The student's descriptive answer.
        scheme:              The model/marking scheme answer.
        evaluation_criteria: JSON string of criteria weights.
        difficulty_level:    LOW | MEDIUM | HIGH
        keywords:            Pre-defined keywords (training only).
        training_mode:       If True, keywords are used directly.

    Returns:
        Module 1 feature dict.
    """
    logger.debug("Module 1: Starting analysis...")

    # --- Preprocessing ---
    pre = preprocess(student_answer)
    cleaned_answer = pre["cleaned_text"]

    # --- Grammar & Spelling ---
    gs = analyze_grammar_spelling(student_answer)

    # --- Semantic Similarity ---
    sem_score = compute_semantic_similarity(cleaned_answer, scheme)

    # --- Concept Coverage ---
    if training_mode and keywords:
        concepts = parse_keywords(keywords)
    else:
        concepts = get_concepts_for_prediction(question, scheme, evaluation_criteria)

    coverage = compute_concept_coverage(cleaned_answer, concepts)

    # --- Reasoning Quality ---
    reasoning = evaluate_reasoning(cleaned_answer, question)

    # --- Contradiction Detection ---
    contradiction = detect_contradictions(cleaned_answer, scheme)

    result = {
        # Scores
        "semantic_similarity_score": sem_score,
        "grammar_score": gs["grammar_score"],
        "spelling_score": gs["spelling_score"],
        # Concept coverage
        "concept_coverage_ratio": coverage["concept_coverage_ratio"],
        "concepts_present": coverage["concepts_present"],
        "concepts_missing": coverage["concepts_missing"],
        # Reasoning
        "reasoning_score": reasoning["reasoning_score"],
        "reasoning_quality": reasoning["reasoning_quality"],
        "reasoning_steps": reasoning["reasoning_steps"],
        # Contradictions
        "contradiction_score": contradiction["contradiction_score"],
        "contradiction_status": contradiction["contradiction_status"],
        "contradiction_details": contradiction["contradiction_details"],
        # Meta
        "difficulty_level": difficulty_level,
        "token_count": pre["token_count"],
    }

    logger.debug(f"Module 1 complete: sem={sem_score}, coverage={coverage['concept_coverage_ratio']}")
    return result
