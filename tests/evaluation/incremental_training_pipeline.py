"""
incremental_training_pipeline.py
────────────────────────────────────────────────────────────────
PHASE 2 — Incremental training and evaluation experiment.

Loads cached Module 1 features and runs 8 training rounds:
  Round 1: Train on 100 records → Test on 100 → Record metrics
  Round 2: Train on 200 records → Test on 100 → Record metrics
  ...
  Round 8: Train on 800 records → Test on 100 → Record metrics

Each round saves a model checkpoint.
All metrics are stored in a JSON history file.
Graphs are generated automatically after all rounds.

Usage:
    python tests/evaluation/incremental_training_pipeline.py

Requires:
    outputs/evaluation/train_features_cache.json
    outputs/evaluation/test_features_cache.json
    (run extract_all_features.py first)
"""

import sys
import json
import numpy as np
from pathlib import Path
from loguru import logger
from datetime import datetime

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    classification_report,
)
from scipy import stats

from src.utils.config_loader import Config
from src.utils.data_loader import parse_evaluation_criteria
from src.utils.model_utils import save_model, load_model, model_exists
from src.module2.weight_learning import (
    train_weight_model, predict_weights, build_feature_matrix, MODEL_NAME as WL_MODEL
)
from src.module2.difficulty_scoring import (
    train_difficulty_model, predict_difficulty_score
)
from src.module2.quality_classifier import (
    train_quality_classifier, predict_quality
)
from src.module2.partial_credit import allocate_partial_credit

# ── Paths ─────────────────────────────────────────────────────
OUT_DIR       = Path("outputs/evaluation")
TRAIN_CACHE   = OUT_DIR / "train_features_cache.json"
TEST_CACHE    = OUT_DIR / "test_features_cache.json"
RESULTS_FILE  = OUT_DIR / "incremental_results.json"
COMPARE_FILE  = OUT_DIR / "human_vs_system.json"
CHECKPOINT_DIR = OUT_DIR / "checkpoints"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

# ── Training rounds ───────────────────────────────────────────
TRAIN_STEPS = [100, 200, 300, 400, 500, 600, 700, 800]


# ── Scoring helper ────────────────────────────────────────────

def score_one(feat: dict, cfg: dict) -> dict:
    """Run Module 2 full pipeline on one cached feature record."""
    criteria_raw = feat.get("evaluation_criteria_raw", "{}")
    w = predict_weights(feat, cfg)
    d = predict_difficulty_score(feat, cfg)
    q = predict_quality(feat, cfg)
    c = allocate_partial_credit(feat, w, d, q, criteria_raw)
    return {
        "scaled_score":      c["scaled_score"],
        "normalized_score":  c["normalized_score"],
        "total_marks":       c["total_marks"],
        "predicted_quality": q["predicted_quality"],
        "quality_confidence":q["quality_confidence"],
    }


def scale_human(feat: dict) -> float:
    """Scale 0-5 human score to question's total_marks scale."""
    criteria    = parse_evaluation_criteria(
        feat.get("evaluation_criteria_raw", "")
    )
    total_marks = criteria.get("total_marks", 5)
    return (feat["target_score"] / 5.0) * total_marks


# ── Checkpoint helpers ────────────────────────────────────────

def save_checkpoint(step: int, cfg: dict):
    """Copy current models to a versioned checkpoint directory."""
    import shutil
    ckpt_dir = CHECKPOINT_DIR / f"model_{step}"
    ckpt_dir.mkdir(exist_ok=True)
    src = Path(cfg["models"]["module2"]["save_dir"])
    for f in src.glob("*.joblib"):
        shutil.copy(f, ckpt_dir / f.name)
    logger.info(f"Checkpoint saved: {ckpt_dir}")


def load_checkpoint(step: int, cfg: dict):
    """Load a specific checkpoint back into the active model directory."""
    import shutil
    ckpt_dir = CHECKPOINT_DIR / f"model_{step}"
    if not ckpt_dir.exists():
        logger.warning(f"Checkpoint model_{step} not found.")
        return
    dst = Path(cfg["models"]["module2"]["save_dir"])
    dst.mkdir(parents=True, exist_ok=True)
    for f in ckpt_dir.glob("*.joblib"):
        shutil.copy(f, dst / f.name)
    logger.info(f"Checkpoint loaded: model_{step}")


# ── Metrics calculation ───────────────────────────────────────

def compute_metrics(
    true_scores: list,
    pred_scores: list,
    true_qualities: list,
    pred_qualities: list,
    step: int,
) -> dict:
    """Compute all evaluation metrics for one training round."""
    ta = np.array(true_scores)
    pa = np.array(pred_scores)

    # ── Regression metrics ────────────────────────────────────
    mae  = float(mean_absolute_error(ta, pa))
    mse  = float(mean_squared_error(ta, pa))
    rmse = float(np.sqrt(mse))
    r2   = float(r2_score(ta, pa))

    # ── Agreement metrics ─────────────────────────────────────
    pearson_r,  pearson_p  = stats.pearsonr(ta, pa)
    spearman_r, spearman_p = stats.spearmanr(ta, pa)
    mean_diff  = float(np.mean(pa - ta))
    std_diff   = float(np.std(pa - ta))

    # ── Accuracy bands ────────────────────────────────────────
    acc_05 = float(np.mean(np.abs(ta - pa) <= 0.5))
    acc_10 = float(np.mean(np.abs(ta - pa) <= 1.0))
    acc_15 = float(np.mean(np.abs(ta - pa) <= 1.5))

    # ── Error analysis ────────────────────────────────────────
    diffs       = pa - ta
    overmark    = int(np.sum(diffs > 1.0))   # AI gave more than 1 mark extra
    undermark   = int(np.sum(diffs < -1.0))  # AI gave more than 1 mark less
    exact       = int(np.sum(np.abs(diffs) <= 0.25))  # near-exact
    large_error = int(np.sum(np.abs(diffs) > 2.0))    # large errors

    # ── Classification metrics ────────────────────────────────
    q_accuracy = float(accuracy_score(true_qualities, pred_qualities))

    # ── Limits of agreement (Bland-Altman) ───────────────────
    loa_upper = mean_diff + 1.96 * std_diff
    loa_lower = mean_diff - 1.96 * std_diff

    return {
        "train_size":         step,
        "test_size":          len(true_scores),
        "timestamp":          datetime.utcnow().isoformat(),

        # Core regression
        "mae":                round(mae,  4),
        "mse":                round(mse,  4),
        "rmse":               round(rmse, 4),
        "r2":                 round(r2,   4),

        # Agreement
        "pearson_r":          round(float(pearson_r),  4),
        "pearson_p":          round(float(pearson_p),  6),
        "spearman_r":         round(float(spearman_r), 4),
        "spearman_p":         round(float(spearman_p), 6),
        "mean_difference":    round(mean_diff, 4),
        "std_difference":     round(std_diff,  4),
        "loa_upper":          round(loa_upper, 4),
        "loa_lower":          round(loa_lower, 4),

        # Accuracy bands
        "accuracy_within_0.5": round(acc_05, 4),
        "accuracy_within_1.0": round(acc_10, 4),
        "accuracy_within_1.5": round(acc_15, 4),

        # Error analysis
        "overmark_count":     overmark,
        "undermark_count":    undermark,
        "exact_count":        exact,
        "large_error_count":  large_error,

        # Classification
        "quality_accuracy":   round(q_accuracy, 4),

        # Raw data for plots
        "true_scores":        [round(float(x), 4) for x in true_scores],
        "pred_scores":        [round(float(x), 4) for x in pred_scores],
    }


# ── Main pipeline ─────────────────────────────────────────────

def run():
    cfg = Config.get()

    if not TRAIN_CACHE.exists() or not TEST_CACHE.exists():
        logger.error(
            "Feature cache not found.\n"
            "Run: python tests/evaluation/extract_all_features.py"
        )
        return

    # Load cached features
    with open(TRAIN_CACHE) as f:
        all_train = [x for x in json.load(f) if not x.get("skipped")]
    with open(TEST_CACHE) as f:
        all_test  = [x for x in json.load(f) if not x.get("skipped")]

    logger.info(f"Train cache: {len(all_train)} | Test cache: {len(all_test)}")

    max_train = len(all_train)
    steps = [s for s in TRAIN_STEPS if s <= max_train]
    if max_train not in steps:
        steps.append(max_train)

    logger.info(f"Planned steps: {steps}")

    all_results      = []
    final_comparisons = []

    # ── Print header ──────────────────────────────────────────
    print("\n" + "="*80)
    print(f"{'Step':>6} | {'MAE':>7} | {'RMSE':>7} | {'R²':>7} | "
          f"{'Pearson':>8} | {'Acc±0.5':>8} | {'Q-Acc':>7}")
    print("-"*80)

    for step in steps:
        logger.info(f"\n{'─'*50}")
        logger.info(f"ROUND: Train on {step} records")

        # Subset of training features
        subset    = all_train[:step]
        targets   = [f["target_score"]  for f in subset]
        qualities = [f["answer_quality"] for f in subset]

        # ── Train Module 2 models ─────────────────────────────
        # These take seconds — XGBoost trains fast
        train_weight_model(subset, targets, cfg)
        train_difficulty_model(subset, targets, cfg)
        train_quality_classifier(subset, qualities, cfg)

        # Save checkpoint for this round
        save_checkpoint(step, cfg)

        # ── Evaluate on fixed test set ────────────────────────
        true_scores, pred_scores       = [], []
        true_qualities, pred_qualities = [], []

        for feat in all_test:
            try:
                result      = score_one(feat, cfg)
                true_scaled = scale_human(feat)

                true_scores.append(true_scaled)
                pred_scores.append(result["scaled_score"])
                true_qualities.append(feat["answer_quality"])
                pred_qualities.append(result["predicted_quality"])
            except Exception as e:
                logger.warning(f"Test record skipped: {e}")

        if not true_scores:
            logger.warning(f"No predictions at step {step}")
            continue

        # ── Compute all metrics ───────────────────────────────
        metrics = compute_metrics(
            true_scores, pred_scores,
            true_qualities, pred_qualities,
            step
        )
        all_results.append(metrics)

        # Print summary row
        print(
            f"{step:>6} | {metrics['mae']:>7.4f} | {metrics['rmse']:>7.4f} | "
            f"{metrics['r2']:>7.4f} | {metrics['pearson_r']:>8.4f} | "
            f"{metrics['accuracy_within_0.5']:>8.2%} | "
            f"{metrics['quality_accuracy']:>7.2%}"
        )

        # Store human vs system for final model
        if step == steps[-1]:
            final_comparisons = [
                {
                    "index":        i,
                    "human_score":  round(float(t), 4),
                    "system_score": round(float(p), 4),
                    "difference":   round(float(p - t), 4),
                    "true_quality": tq,
                    "pred_quality": pq,
                }
                for i, (t, p, tq, pq)
                in enumerate(zip(true_scores, pred_scores,
                                 true_qualities, pred_qualities))
            ]

            logger.info("\nFinal Model Classification Report:")
            print(classification_report(true_qualities, pred_qualities,
                                        zero_division=0))

    print("="*80)

    # ── Save results ──────────────────────────────────────────
    with open(RESULTS_FILE, "w") as f:
        json.dump(all_results, f, indent=2)
    logger.success(f"Results saved → {RESULTS_FILE}")

    with open(COMPARE_FILE, "w") as f:
        json.dump(final_comparisons, f, indent=2)
    logger.success(f"Comparison saved → {COMPARE_FILE}")

    # ── Print final summary table ─────────────────────────────
    print("\n" + "="*65)
    print("FINAL RESULTS SUMMARY")
    print("="*65)
    print(f"{'Metric':<25} | {'Best Value':>10} | {'At Train Size':>14}")
    print("-"*65)

    mae_vals  = [r["mae"]  for r in all_results]
    r2_vals   = [r["r2"]   for r in all_results]
    sizes     = [r["train_size"] for r in all_results]

    print(f"{'Best MAE':<25} | {min(mae_vals):>10.4f} | "
          f"{sizes[mae_vals.index(min(mae_vals))]:>14}")
    print(f"{'Best R²':<25} | {max(r2_vals):>10.4f} | "
          f"{sizes[r2_vals.index(max(r2_vals))]:>14}")
    print("="*65)

    logger.success(
        "\nNext step: python tests/evaluation/plot_results.py"
    )

    return all_results


if __name__ == "__main__":
    run()