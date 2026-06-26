"""
train_module2.py
Module 2 Training Pipeline.

Trains:
  - 2.1 Weight Learning Model  (XGBoost/RF Regressor)
  - 2.2 Difficulty-Aware Model (XGBoost/LightGBM Regressor)
  - 2.3 Quality Classifier     (XGBoost/RF Classifier)

Requires Module 1 features to exist at: data/processed/module1_train_features.json
Run train_module1.py first.
"""
import json
import sys
from pathlib import Path
from loguru import logger

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.config_loader import Config
from src.module2.weight_learning import train_weight_model
from src.module2.difficulty_scoring import train_difficulty_model
from src.module2.quality_classifier import train_quality_classifier


def _load_features() -> list[dict]:
    feat_path = Path("data/processed/module1_train_features.json")
    if not feat_path.exists():
        raise FileNotFoundError(
            f"Module 1 features not found at {feat_path}. "
            "Please run training/train_module1.py first."
        )
    with open(feat_path) as f:
        return json.load(f)


def run(cfg: dict = None):
    if cfg is None:
        cfg = Config.get()

    logger.info("=" * 60)
    logger.info("MODULE 2 TRAINING")
    logger.info("=" * 60)

    features = _load_features()
    logger.info(f"Loaded {len(features)} training feature records.")

    targets = [f["target_score"] for f in features]
    quality_labels = [f.get("answer_quality", "BASIC") for f in features]

    # --- 2.1 Weight Learning Model ---
    logger.info("Training Model 2.1: Weight Learning Model...")
    train_weight_model(features, targets, cfg)

    # --- 2.2 Difficulty-Aware Scoring ---
    logger.info("Training Model 2.2: Difficulty-Aware Scoring Model...")
    train_difficulty_model(features, targets, cfg)

    # --- 2.3 Answer Quality Classifier ---
    logger.info("Training Model 2.3: Answer Quality Classifier...")
    train_quality_classifier(features, quality_labels, cfg)

    logger.success("Module 2 training complete.")


if __name__ == "__main__":
    run()
