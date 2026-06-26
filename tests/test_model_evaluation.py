"""
test_model_evaluation.py
Evaluate trained model performance on the test split.
Produces MAE, R², and per-quality classification report.
Requires trained models and Google Sheets access.
"""
import sys
import json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score, classification_report
from loguru import logger

from src.utils.config_loader import Config
from src.utils.data_loader import load_splits, get_target_score, get_col, parse_evaluation_criteria
from prediction.predict_pipeline import evaluate_single


def run_model_evaluation():
    cfg = Config.get()
    cols = cfg["dataset"]["columns"]

    logger.info("Loading test split...")
    _, test_df, _ = load_splits(cfg)

    if test_df.empty:
        logger.warning("Test split is empty. Skipping model evaluation.")
        return

    true_scores, pred_scores = [], []
    true_qualities, pred_qualities = [], []

    for _, row in test_df.iterrows():
        question = str(row.get(cols["question"], ""))
        answer = str(row.get(cols["synthetic_answer"], ""))
        scheme = str(row.get(cols["scheme"], ""))
        criteria = str(row.get(cols["evaluation_criteria"], ""))
        difficulty = str(row.get(cols["difficulty_level"], "MEDIUM")).upper()

        if not answer.strip():
            continue

        try:
            report = evaluate_single(
                question=question,
                student_answer=answer,
                scheme=scheme,
                evaluation_criteria_raw=criteria,
                difficulty_level=difficulty,
                question_id=str(row.get(cols["question_id"], "")),
                cfg=cfg,
            )
            # Scale true score to same range as predicted
            true_raw = get_target_score(row, cfg)
            criteria_parsed = parse_evaluation_criteria(criteria)
            total_marks = criteria_parsed.get("total_marks", 10)
            true_scaled = (true_raw / 5.0) * total_marks

            true_scores.append(true_scaled)
            pred_scores.append(report["scaled_score"])
            true_qualities.append(str(row.get(cols["answer_quality"], "BASIC")).upper())
            pred_qualities.append(report["predicted_quality"])

        except Exception as e:
            logger.warning(f"Skipping row due to error: {e}")

    if not true_scores:
        logger.error("No test predictions could be made.")
        return

    mae = mean_absolute_error(true_scores, pred_scores)
    r2 = r2_score(true_scores, pred_scores)
    logger.info(f"\n📊 Score Regression Results:")
    logger.info(f"   MAE : {mae:.4f}")
    logger.info(f"   R²  : {r2:.4f}")
    logger.info(f"   N   : {len(true_scores)}")

    if true_qualities and pred_qualities:
        logger.info("\n📊 Quality Classification Report:")
        report = classification_report(true_qualities, pred_qualities, zero_division=0)
        logger.info(f"\n{report}")

    # Save evaluation results
    results = {
        "mae": mae,
        "r2": r2,
        "n_samples": len(true_scores),
        "true_scores": true_scores,
        "pred_scores": pred_scores,
    }
    out = Path("outputs/reports/model_evaluation.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    logger.success(f"Evaluation results saved to {out}")


if __name__ == "__main__":
    run_model_evaluation()
