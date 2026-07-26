"""
train_module1.py
Module 1 Training Pipeline.

Module 1 uses the integrated Cleanstream pipeline with SBERT/TF-IDF,
generated or reference concepts, DeBERTa-style NLI, and language features.
This script runs Module 1 over the training set to generate
feature vectors for Module 2 training. Results are saved to disk.
"""
import json
import sys
import pandas as pd
from pathlib import Path
from loguru import logger
from tqdm import tqdm

# Allow imports from project root
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.config_loader import Config
from src.utils.data_loader import load_splits, get_target_score
from src.module1.analyzer import analyze_records


def run(cfg: dict = None):
    if cfg is None:
        cfg = Config.get()

    logger.info("=" * 60)
    logger.info("MODULE 1 TRAINING — Feature Extraction")
    logger.info("=" * 60)

    train_df, _, _ = load_splits(cfg)

    if train_df.empty:
        logger.error("Training dataset is empty. Check your Google Sheet and 'purpose' column.")
        return []

    cols = cfg["dataset"]["columns"]
    valid_rows = []
    for _, row in train_df.iterrows():
        answer = str(row.get(cols["synthetic_answer"], ""))
        if not answer or answer.strip() == "":
            logger.warning(f"Skipping row with empty synthetic_answer (id={row.get(cols['id'], '?')})")
            continue
        valid_rows.append(row)

    if not valid_rows:
        logger.error("No non-empty training answers were available for Module 1.")
        return []

    valid_df = pd.DataFrame(valid_rows)
    module1_outputs = analyze_records(valid_df, cfg=cfg, training_mode=True)

    features = []
    for row, output in tqdm(
        zip(valid_rows, module1_outputs),
        total=len(module1_outputs),
        desc="Module 1 Feature Packaging",
    ):
        output["target_score"] = get_target_score(row, cfg)
        output["answer_quality"] = str(row.get(cols["answer_quality"], "BASIC")).upper()
        output["row_id"] = str(row.get(cols["id"], ""))
        features.append(output)

    # Save features
    out_path = Path("data/processed/module1_train_features.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(features, f, indent=2)

    logger.success(f"Module 1 feature extraction complete. {len(features)} records saved to {out_path}")
    return features


if __name__ == "__main__":
    run()
