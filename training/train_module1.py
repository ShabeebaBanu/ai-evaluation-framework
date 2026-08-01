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
from training.reporting import generate_dataset_report, generate_module1_report
from training.supervised_artifacts import train_module1_supervised_artifacts


def run(cfg: dict = None):
    if cfg is None:
        cfg = Config.get()

    logger.info("=" * 60)
    logger.info("MODULE 1 TRAINING — Feature Extraction")
    logger.info("=" * 60)

    train_df, test_df, predict_df = load_splits(cfg)
    split_frames = []
    if not train_df.empty:
        split_frames.append(train_df.assign(_split="train"))
    if not test_df.empty:
        split_frames.append(test_df.assign(_split="test"))
    if not predict_df.empty:
        split_frames.append(predict_df.assign(_split="predict"))
    if split_frames:
        generate_dataset_report(pd.concat(split_frames, ignore_index=True), cfg)

    if train_df.empty:
        logger.error("Training dataset is empty. Check your Google Sheet and 'purpose' column.")
        return []

    features = _extract_split_features(train_df, cfg, split_name="train")

    test_features = []
    if not test_df.empty:
        test_features = _extract_split_features(test_df, cfg, split_name="test")

    predict_features = []
    if not predict_df.empty:
        predict_features = _extract_split_features(predict_df, cfg, split_name="predict")

    generate_module1_report(features, test_features)
    train_module1_supervised_artifacts(features, test_features, cfg)

    logger.success(
        f"Module 1 feature extraction complete. "
        f"{len(features)} train, {len(test_features)} test, "
        f"and {len(predict_features)} predict records saved."
    )
    return features


def _extract_split_features(
    dataframe: pd.DataFrame,
    cfg: dict,
    split_name: str,
) -> list[dict]:
    cols = cfg["dataset"]["columns"]
    valid_rows = []
    for _, row in dataframe.iterrows():
        answer = str(row.get(cols["synthetic_answer"], ""))
        if not answer or answer.strip() == "":
            logger.warning(f"Skipping row with empty synthetic_answer (id={row.get(cols['id'], '?')})")
            continue
        valid_rows.append(row)

    if not valid_rows:
        logger.error(f"No non-empty {split_name} answers were available for Module 1.")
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
        output["evaluation_criteria_raw"] = str(row.get(cols["evaluation_criteria"], "{}"))
        features.append(output)

    out_path = Path(f"data/processed/module1_{split_name}_features.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(features, f, indent=2)

    logger.success(f"Saved {len(features)} Module 1 {split_name} feature records to {out_path}")
    return features


if __name__ == "__main__":
    run()
