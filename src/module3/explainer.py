"""
explainer.py
Module 3 entry point — generates feedback, checks consistency, verifies fairness,
and produces the final explainability summary.
"""
from loguru import logger
from src.module3.feedback_generator import generate_feedback
from src.module3.consistency_engine import check_consistency, add_to_history
from src.module3.fairness_verifier import verify_fairness
from src.utils.config_loader import Config


def explain(
    question: str,
    student_answer: str,
    module1_output: dict,
    module2_output: dict,
    question_id: str = "",
    cfg: dict = None,
) -> dict:
    """
    Full Module 3 explainability pipeline.

    Returns:
        feedback              (str)
        missing_concepts      (list with priority rank)
        consistency_status    (str)
        consistency_note      (str)
        fairness_status       (str)
        fairness_report       (list)
        explainability_summary (dict)
    """
    if cfg is None:
        cfg = Config.get()

    logger.debug("Module 3: Generating explanation...")

    # --- Feedback ---
    feedback = generate_feedback(question, student_answer, module1_output, module2_output)

    # --- Missing Concepts (priority-ranked) ---
    missing = module1_output.get("concepts_missing", [])
    # Rank by how important the missing concept likely is (heuristic: length as proxy for specificity)
    ranked_missing = sorted(missing, key=lambda c: len(c.split()), reverse=True)

    # --- Consistency Check ---
    scaled_score = module2_output.get("scaled_score", 0)
    consistency = check_consistency(student_answer, scaled_score)

    # Store to history for future comparisons
    add_to_history(student_answer, scaled_score, question_id)

    # --- Fairness Verification ---
    fairness = verify_fairness(module1_output, module2_output)

    # --- Explainability Summary ---
    explainability_summary = {
        "score_breakdown": {
            "concept_marks": module2_output.get("concept_marks"),
            "reasoning_marks": module2_output.get("reasoning_marks"),
            "explanation_marks": module2_output.get("explanation_marks"),
            "organization_marks": module2_output.get("organization_marks"),
            "relevance_marks": module2_output.get("relevance_marks"),
            "completeness_marks": module2_output.get("completeness_marks"),
            "penalty_marks": module2_output.get("penalty_marks"),
        },
        "semantic_similarity": module1_output.get("semantic_similarity_score"),
        "concept_coverage": module1_output.get("concept_coverage_ratio"),
        "reasoning_quality": module1_output.get("reasoning_quality"),
        "contradiction_status": module1_output.get("contradiction_status"),
        "answer_quality": module2_output.get("predicted_quality"),
        "final_score": module2_output.get("score_display"),
    }

    logger.debug(f"Module 3 complete: fairness={fairness['fairness_status']}, consistency={consistency['consistency_status']}")

    return {
        "feedback": feedback,
        "missing_concepts": ranked_missing,
        "consistency_status": consistency["consistency_status"],
        "consistency_note": consistency["consistency_note"],
        "similar_answers": consistency.get("similar_answers", []),
        "fairness_status": fairness["fairness_status"],
        "fairness_report": fairness["fairness_report"],
        "explainability_summary": explainability_summary,
    }
