"""
train_module3.py
Module 3 Training Pipeline.

Module 3 uses a pre-trained FLAN-T5-Small model (no fine-tuning in this version).
This script pre-loads all models, populates the answer history store from
training data for consistency checking, and validates the pipeline end-to-end.

For future enhancement: Fine-tune FLAN-T5 on (question, answer, examiner_feedback) pairs.
"""
import json
import sys
from pathlib import Path
from loguru import logger
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.config_loader import Config
from src.utils.data_loader import load_splits, get_col
from src.module3.consistency_engine import add_to_history, _HISTORY_FILE
from src.module3.feedback_generator import get_model_and_tokenizer
from training.supervised_artifacts import train_module3_supervised_artifacts


def run(cfg: dict = None):
    if cfg is None:
        cfg = Config.get()

    logger.info("=" * 60)
    logger.info("MODULE 3 TRAINING — History Seeding + Model Preload")
    logger.info("=" * 60)

    # Pre-load FLAN-T5
    logger.info("Pre-loading FLAN-T5-Small model...")
    get_model_and_tokenizer()
    logger.info("FLAN-T5 loaded successfully.")

    # Seed answer history from training set
    logger.info("Seeding consistency history from training data...")
    train_df, _, _ = load_splits(cfg)
    cols = cfg["dataset"]["columns"]

    # Clear existing history to avoid duplicates on re-train
    if _HISTORY_FILE.exists():
        _HISTORY_FILE.unlink()
        logger.info("Cleared existing answer history.")

    feat_path = Path("data/processed/module1_train_features.json")
    if not feat_path.exists():
        logger.warning("Module 1 features not found; skipping history seeding.")
        logger.success("Module 3 setup complete (no history seeded).")
        return

    with open(feat_path) as f:
        features = json.load(f)

    test_feat_path = Path("data/processed/module1_test_features.json")
    test_features = []
    if test_feat_path.exists():
        with open(test_feat_path) as f:
            test_features = json.load(f)

    for i, (_, row) in enumerate(tqdm(train_df.iterrows(), total=len(train_df), desc="Seeding history")):
        answer = str(row.get(cols["synthetic_answer"], ""))
        if not answer.strip():
            continue
        score = features[i]["target_score"] if i < len(features) else 0.0
        question_id = str(row.get(cols["question_id"], ""))
        add_to_history(answer, score, question_id)

    train_module3_supervised_artifacts(features, test_features, cfg)

    logger.success(f"Module 3 setup complete. {len(features)} answers seeded into history.")


if __name__ == "__main__":
    run()
