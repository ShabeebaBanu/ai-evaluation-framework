"""
predict_pipeline.py
Full Prediction Pipeline Orchestrator.

Runs all three modules in sequence and produces a complete evaluation report.

Usage (single answer):
    python prediction/predict_pipeline.py

Usage (batch from Google Sheet 'predict' rows):
    python prediction/predict_pipeline.py --batch
"""
import sys
import json
import argparse
from pathlib import Path
from loguru import logger

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.config_loader import Config
from src.utils.data_loader import load_splits, get_col, parse_evaluation_criteria
from prediction.predict_module1 import run as m1_predict
from prediction.predict_module2 import run as m2_predict
from prediction.predict_module3 import run as m3_predict


def evaluate_single(
    question: str,
    student_answer: str,
    scheme: str,
    evaluation_criteria_raw: str,
    difficulty_level: str = "MEDIUM",
    question_id: str = "",
    cfg: dict = None,
) -> dict:
    """
    Run the full 3-module evaluation pipeline for a single answer.

    Returns a complete EvaluationReport dict.
    """
    if cfg is None:
        cfg = Config.get()

    logger.info(f"Evaluating answer for question_id='{question_id}'...")

    # --- Module 1 ---
    m1 = m1_predict(
        question=question,
        student_answer=student_answer,
        scheme=scheme,
        evaluation_criteria=evaluation_criteria_raw,
        difficulty_level=difficulty_level,
        question_id=question_id,
        cfg=cfg,
    )

    # --- Module 2 ---
    m2 = m2_predict(
        module1_output=m1,
        evaluation_criteria_raw=evaluation_criteria_raw,
        cfg=cfg,
    )

    # --- Module 3 ---
    m3 = m3_predict(
        question=question,
        student_answer=student_answer,
        module1_output=m1,
        module2_output=m2,
        question_id=question_id,
        cfg=cfg,
    )

    report = {
        "question_id": question_id,
        "question": question,
        "student_answer_preview": student_answer[:200],
        "difficulty_level": difficulty_level,
        # Final score
        "final_score": m2.get("score_display"),
        "scaled_score": m2.get("scaled_score"),
        "total_marks": m2.get("total_marks"),
        "normalized_score": m2.get("normalized_score"),
        # Quality
        "predicted_quality": m2.get("predicted_quality"),
        "quality_confidence": m2.get("quality_confidence"),
        # Module 1 features
        "module1": {k: v for k, v in m1.items() if k not in ("reasoning_steps", "contradiction_details")},
        # Module 2 breakdown
        "module2": m2,
        # Module 3 explanations
        "feedback": m3.get("feedback"),
        "missing_concepts": m3.get("missing_concepts"),
        "consistency_status": m3.get("consistency_status"),
        "consistency_note": m3.get("consistency_note"),
        "fairness_status": m3.get("fairness_status"),
        "fairness_report": m3.get("fairness_report"),
        "explainability_summary": m3.get("explainability_summary"),
    }

    logger.success(f"Evaluation complete: {m2.get('score_display')} | Quality: {m2.get('predicted_quality')}")
    return report


def run_batch(cfg: dict = None):
    """Run prediction on all rows with purpose='predict' from Google Sheet."""
    if cfg is None:
        cfg = Config.get()

    logger.info("Running batch prediction on 'predict' dataset rows...")
    _, _, predict_df = load_splits(cfg)

    if predict_df.empty:
        logger.warning("No rows with purpose='predict' found.")
        return []

    cols = cfg["dataset"]["columns"]
    reports = []

    for _, row in predict_df.iterrows():
        report = evaluate_single(
            question=str(row.get(cols["question"], "")),
            student_answer=str(row.get(cols["synthetic_answer"], "")),
            scheme=str(row.get(cols["scheme"], "")),
            evaluation_criteria_raw=str(row.get(cols["evaluation_criteria"], "")),
            difficulty_level=str(row.get(cols["difficulty_level"], "MEDIUM")).upper(),
            question_id=str(row.get(cols["question_id"], "")),
            cfg=cfg,
        )
        reports.append(report)

    out_path = Path("outputs/reports/batch_predictions.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(reports, f, indent=2, default=str)

    logger.success(f"Batch prediction complete. {len(reports)} reports saved to {out_path}")
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", action="store_true", help="Run batch prediction from Google Sheet")
    args = parser.parse_args()

    cfg = Config.get()

    if args.batch:
        run_batch(cfg)
    else:
        # Demo single prediction
        result = evaluate_single(
            question="Explain the process of photosynthesis and its importance to life on Earth.",
            student_answer=(
                "Photosynthesis is the process by which plants convert sunlight into food. "
                "It uses carbon dioxide and water, and produces glucose and oxygen as a result. "
                "Because of this, photosynthesis is the foundation of most food chains on Earth."
            ),
            scheme=(
                "Photosynthesis occurs in chloroplasts. Light-dependent reactions produce ATP. "
                "Calvin cycle fixes CO2. Produces O2 as byproduct. Importance: primary energy "
                "source, oxygen production, carbon cycle."
            ),
            evaluation_criteria_raw='{"concept_marks_weight":3,"reasoning_marks_weight":2,"total_marks": 5}',
            difficulty_level="MEDIUM",
            question_id="Q001",
            cfg=cfg,
        )
        print(json.dumps(result, indent=2, default=str))
