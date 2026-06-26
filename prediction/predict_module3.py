"""
predict_module3.py
Module 3 Prediction — Generate feedback and verify consistency/fairness.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.module3.explainer import explain
from src.utils.config_loader import Config


def run(
    question: str,
    student_answer: str,
    module1_output: dict,
    module2_output: dict,
    question_id: str = "",
    cfg: dict = None,
) -> dict:
    if cfg is None:
        cfg = Config.get()
    return explain(question, student_answer, module1_output, module2_output, question_id, cfg)


if __name__ == "__main__":
    import json
    sample_m1 = {
        "semantic_similarity_score": 0.78,
        "concept_coverage_ratio": 0.67,
        "reasoning_score": 0.55,
        "reasoning_quality": "GOOD",
        "contradiction_score": 0.10,
        "contradiction_status": "NONE",
        "contradiction_details": [],
        "concepts_missing": ["Calvin cycle", "thylakoid reactions"],
        "grammar_score": 0.90,
        "spelling_score": 0.95,
        "token_count": 85,
    }
    sample_m2 = {
        "predicted_quality": "GOOD",
        "quality_confidence": 0.82,
        "concept_marks": 1.8,
        "reasoning_marks": 1.2,
        "explanation_marks": 1.5,
        "organization_marks": 0.9,
        "relevance_marks": 0.8,
        "completeness_marks": 0.7,
        "penalty_marks": 0.0,
        "normalized_score": 3.8,
        "scaled_score": 7.6,
        "total_marks": 10,
        "score_display": "7.6 / 10",
    }
    result = run(
        question="Explain photosynthesis.",
        student_answer="Photosynthesis converts sunlight to glucose using CO2 and water.",
        module1_output=sample_m1,
        module2_output=sample_m2,
    )
    print(json.dumps(result, indent=2, default=str))
