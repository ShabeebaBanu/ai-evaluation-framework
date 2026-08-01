"""
test_module2_independent.py
════════════════════════════════════════════════════════════════
Independent train and test script for Module 2.
Trains all three Module 2 ML models and evaluates them on
the cached test features, producing full evaluation metrics
and saving evidence to disk.

Requires:
    outputs/evaluation/train_features_cache.json  (from Module 1)
    outputs/evaluation/test_features_cache.json   (from Module 1)

Outputs:
    models/module2/*.joblib          (3 trained model files)
    outputs/module2_test/module2_training_report.json
    outputs/module2_test/module2_evaluation_report.json
    outputs/module2_test/module2_sample_predictions.json

Usage:
    python tests/module2/test_module2_independent.py
════════════════════════════════════════════════════════════════
"""

import sys
import json
import numpy as np
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from loguru import logger
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error,
    r2_score, accuracy_score, classification_report,
)

from src.utils.config_loader import Config
from src.utils.data_loader import parse_evaluation_criteria
from src.utils.model_utils import model_exists

TRAIN_CACHE  = Path("outputs/evaluation/train_features_cache.json")
TEST_CACHE   = Path("outputs/evaluation/test_features_cache.json")
OUT_DIR      = Path("outputs/module2_test")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_cache(path: Path, label: str) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(
            f"{label} cache not found at {path}\n"
            "Run Module 1 first: python tests/module1/run_module1_extraction.py"
        )
    with open(path) as f:
        records = [r for r in json.load(f) if not r.get("skipped")]
    logger.info(f"{label}: {len(records)} valid records loaded")
    return records


def separator(title: str):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


def scale_human_score(feat: dict) -> float:
    criteria    = parse_evaluation_criteria(feat.get("evaluation_criteria_raw", ""))
    total_marks = criteria.get("total_marks", 5)
    return (feat["target_score"] / 5.0) * total_marks


def score_one(feat: dict, cfg: dict) -> dict:
    from src.module2.weight_learning import predict_weights
    from src.module2.difficulty_scoring import predict_difficulty_score
    from src.module2.quality_classifier import predict_quality
    from src.module2.partial_credit import allocate_partial_credit

    criteria_raw = feat.get("evaluation_criteria_raw", "{}")
    w = predict_weights(feat, cfg)
    d = predict_difficulty_score(feat, cfg)
    q = predict_quality(feat, cfg)
    c = allocate_partial_credit(feat, w, d, q, criteria_raw)
    return {
        "scaled_score":      c["scaled_score"],
        "normalized_score":  c["normalized_score"],
        "total_marks":       c["total_marks"],
        "score_display":     c["score_display"],
        "predicted_quality": q["predicted_quality"],
        "quality_confidence":q["quality_confidence"],
        "concept_marks":     c["concept_marks"],
        "reasoning_marks":   c["reasoning_marks"],
        "explanation_marks": c["explanation_marks"],
        "organization_marks":c["organization_marks"],
        "relevance_marks":   c["relevance_marks"],
        "completeness_marks":c["completeness_marks"],
        "penalty_marks":     c["penalty_marks"],
    }


def train_all_models(train_records: list[dict], cfg: dict) -> dict:
    from src.module2.weight_learning import train_weight_model
    from src.module2.difficulty_scoring import train_difficulty_model
    from src.module2.quality_classifier import train_quality_classifier

    targets   = [r["target_score"]  for r in train_records]
    qualities = [r["answer_quality"] for r in train_records]

    separator("TRAINING Model 2.1 — Weight Learning Model (XGBoost Regressor)")
    model_wl, enc_wl = train_weight_model(train_records, targets, cfg)
    logger.success("Weight Learning Model: TRAINED")

    separator("TRAINING Model 2.2 — Difficulty-Aware Scoring Model (XGBoost/LightGBM)")
    model_diff, enc_diff = train_difficulty_model(train_records, targets, cfg)
    logger.success("Difficulty-Aware Model: TRAINED")

    separator("TRAINING Model 2.3 — Answer Quality Classifier (XGBoost Classifier)")
    model_qc, enc_qc = train_quality_classifier(train_records, qualities, cfg)
    logger.success("Quality Classifier: TRAINED")

    # Verify model files exist
    save_dir = cfg["models"]["module2"]["save_dir"]
    expected_files = [
        "weight_learning_model.joblib",
        "difficulty_scoring_model.joblib",
        "quality_classifier.joblib",
        "difficulty_encoder_v2.joblib",
        "quality_label_encoder.joblib",
        "difficulty_encoder.joblib",
    ]
    found_files = list(Path(save_dir).glob("*.joblib"))
    print(f"\n  Model files created in {save_dir}:")
    for f in found_files:
        size_kb = f.stat().st_size // 1024
        print(f"    ✓ {f.name}  ({size_kb} KB)")

    return {"models_trained": 3, "save_dir": save_dir,
            "files": [f.name for f in found_files]}


def evaluate_on_test(test_records: list[dict], cfg: dict) -> dict:
    separator("EVALUATING Module 2 on test set")

    true_scores, pred_scores       = [], []
    true_qualities, pred_qualities = [], []
    sample_predictions             = []

    for i, feat in enumerate(test_records):
        try:
            result      = score_one(feat, cfg)
            true_scaled = scale_human_score(feat)

            true_scores.append(true_scaled)
            pred_scores.append(result["scaled_score"])
            true_qualities.append(feat["answer_quality"])
            pred_qualities.append(result["predicted_quality"])

            # Collect first 10 for sample output
            if i < 10:
                sample_predictions.append({
                    "index":             i,
                    "human_score":       round(true_scaled, 4),
                    "ai_predicted_score":round(result["scaled_score"], 4),
                    "difference":        round(result["scaled_score"] - true_scaled, 4),
                    "score_display":     result["score_display"],
                    "predicted_quality": result["predicted_quality"],
                    "true_quality":      feat["answer_quality"],
                    "score_breakdown": {
                        "concept_marks":     result["concept_marks"],
                        "reasoning_marks":   result["reasoning_marks"],
                        "explanation_marks": result["explanation_marks"],
                        "organization_marks":result["organization_marks"],
                        "relevance_marks":   result["relevance_marks"],
                        "completeness_marks":result["completeness_marks"],
                        "penalty_marks":     result["penalty_marks"],
                    }
                })
        except Exception as e:
            logger.warning(f"Test record {i} skipped: {e}")

    if not true_scores:
        logger.error("No test predictions could be made.")
        return {}

    ta = np.array(true_scores)
    pa = np.array(pred_scores)

    mae  = float(mean_absolute_error(ta, pa))
    mse  = float(mean_squared_error(ta, pa))
    rmse = float(np.sqrt(mse))
    r2   = float(r2_score(ta, pa))
    acc05= float(np.mean(np.abs(ta - pa) <= 0.5))
    acc10= float(np.mean(np.abs(ta - pa) <= 1.0))
    qacc = float(accuracy_score(true_qualities, pred_qualities))

    # Print results
    print(f"\n  Regression Metrics (Score Prediction):")
    print(f"    MAE  = {mae:.4f}")
    print(f"    MSE  = {mse:.4f}")
    print(f"    RMSE = {rmse:.4f}")
    print(f"    R²   = {r2:.4f}")
    print(f"    Accuracy within ±0.5 = {acc05:.2%}")
    print(f"    Accuracy within ±1.0 = {acc10:.2%}")
    print(f"\n  Classification Metric (Quality Label):")
    print(f"    Quality Accuracy = {qacc:.2%}")
    print(f"\n  Classification Report:")
    print(classification_report(true_qualities, pred_qualities, zero_division=0))

    print(f"\n  Sample Predictions (first 10 test answers):")
    print(f"  {'#':>3} | {'Human':>8} | {'AI Pred':>8} | {'Diff':>7} | {'True Q':>12} | {'Pred Q':>12}")
    print(f"  {'-'*60}")
    for p in sample_predictions:
        print(f"  {p['index']:>3} | {p['human_score']:>8.4f} | {p['ai_predicted_score']:>8.4f} | "
              f"{p['difference']:>+7.4f} | {p['true_quality']:>12} | {p['predicted_quality']:>12}")

    return {
        "n_test_records": len(true_scores),
        "regression_metrics": {
            "mae":  round(mae,  4),
            "mse":  round(mse,  4),
            "rmse": round(rmse, 4),
            "r2":   round(r2,   4),
            "accuracy_within_0.5": round(acc05, 4),
            "accuracy_within_1.0": round(acc10, 4),
        },
        "classification_metrics": {
            "quality_accuracy": round(qacc, 4),
        },
        "sample_predictions": sample_predictions,
    }


def test_partial_credit_engine():
    separator("TEST — Partial Credit Allocation Engine (Rule-Based)")
    from src.module2.partial_credit import allocate_partial_credit

    sample_m1 = {
        "semantic_similarity_score": 0.78,
        "concept_coverage_ratio":    0.68,
        "reasoning_score":           0.62,
        "contradiction_score":       0.09,
        "grammar_score":             0.87,
        "spelling_score":            0.91,
        "contradiction_status":      "NONE",
        "difficulty_level":          "MEDIUM",
        "token_count":               85,
    }
    sample_weight = {"weight_predicted_score": 3.0, "learned_feature_weights": {}}
    sample_diff   = {"difficulty_adjusted_score": 3.1}
    sample_quality= {"predicted_quality": "GOOD", "quality_confidence": 0.82}
    sample_criteria = '{"concept_marks_weight":3,"reasoning_marks_weight":2,"explanation_depth_weight":2,"organization_weight":1,"relevance_weight":1,"completeness_weight":1,"contradiction_penalty":-1,"total_marks":5}'

    result = allocate_partial_credit(
        sample_m1, sample_weight, sample_diff, sample_quality, sample_criteria
    )

    print("\n  Partial Credit Breakdown:")
    for k, v in result.items():
        print(f"    {k}: {v}")

    assert 0 <= result["scaled_score"] <= result["total_marks"], "Score out of range"
    assert result["penalty_marks"] == 0.0, "No penalty expected for NONE contradiction"
    logger.success(f"Partial Credit Engine: PASSED (score={result['score_display']})")
    return result


def main():
    print("\n" + "█"*60)
    print("  MODULE 2 INDEPENDENT TRAIN + TEST")
    print("  Human-Like Scoring and Partial Credit Allocation")
    print("█"*60)
    print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    cfg = Config.get()

    # Load cached features
    train_records = load_cache(TRAIN_CACHE, "TRAIN")
    test_records  = load_cache(TEST_CACHE,  "TEST")

    # Test partial credit engine (no training needed)
    credit_result = test_partial_credit_engine()

    # Train all three models
    training_report = train_all_models(train_records, cfg)

    # Evaluate on test set
    eval_report = evaluate_on_test(test_records, cfg)

    # Save all reports
    training_path = OUT_DIR / "module2_training_report.json"
    with open(training_path, "w") as f:
        json.dump({
            "module":    "Module 2",
            "run_date":  datetime.now().isoformat(),
            "training":  training_report,
            "partial_credit_test": credit_result,
        }, f, indent=2)

    eval_path = OUT_DIR / "module2_evaluation_report.json"
    with open(eval_path, "w") as f:
        json.dump({
            "module":   "Module 2",
            "run_date": datetime.now().isoformat(),
            "evaluation": eval_report,
        }, f, indent=2)

    sample_path = OUT_DIR / "module2_sample_predictions.json"
    with open(sample_path, "w") as f:
        json.dump(eval_report.get("sample_predictions", []), f, indent=2)

    separator("SUMMARY")
    metrics = eval_report.get("regression_metrics", {})
    print(f"  Models trained:          3 (Weight, Difficulty, Quality)")
    print(f"  Test records evaluated:  {eval_report.get('n_test_records', 0)}")
    print(f"  MAE:                     {metrics.get('mae', 'N/A')}")
    print(f"  RMSE:                    {metrics.get('rmse', 'N/A')}")
    print(f"  R²:                      {metrics.get('r2', 'N/A')}")
    print(f"  Acc ±0.5:                {metrics.get('accuracy_within_0.5', 0):.2%}")
    print(f"  Quality Accuracy:        {eval_report.get('classification_metrics', {}).get('quality_accuracy', 0):.2%}")
    print(f"\n  Evidence files saved:")
    print(f"    {training_path}")
    print(f"    {eval_path}")
    print(f"    {sample_path}")

    logger.success("MODULE 2 INDEPENDENT TRAIN + TEST: COMPLETE ✓")


if __name__ == "__main__":
    main()
