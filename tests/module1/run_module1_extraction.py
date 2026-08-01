"""
run_module1_extraction.py
════════════════════════════════════════════════════════════════
Runs Module 1 feature extraction independently from the rest
of the pipeline. Reads from Google Sheets, processes all train
and test records through Module 1, and saves features to disk.

This is the standalone evidence that Module 1 works independently
on real dataset records.

Outputs:
    outputs/evaluation/train_features_cache.json
    outputs/evaluation/test_features_cache.json
    outputs/module1_test/module1_extraction_report.json

Usage:
    python tests/module1/run_module1_extraction.py
════════════════════════════════════════════════════════════════
"""

import sys
import json
from pathlib import Path
from datetime import datetime
from tqdm import tqdm
from loguru import logger

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.utils.config_loader import Config
from src.utils.data_loader import load_splits, get_target_score

OUT_DIR     = Path("outputs/evaluation")
OUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR  = Path("outputs/module1_test")
REPORT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_CACHE = OUT_DIR / "train_features_cache.json"
TEST_CACHE  = OUT_DIR / "test_features_cache.json"


def process_record(row, cols, cfg, training_mode: bool) -> dict | None:
    from src.module1 import analyzer
    answer = str(row.get(cols["synthetic_answer"], ""))
    if not answer.strip():
        return None
    record = analyzer.analyze(
        question=str(row.get(cols["question"], "")),
        student_answer=answer,
        scheme=str(row.get(cols["scheme"], "")),
        evaluation_criteria=str(row.get(cols["evaluation_criteria"], "")),
        difficulty_level=str(row.get(cols["difficulty_level"], "MEDIUM")).upper(),
        keywords=row.get(cols["keywords"], ""),
        training_mode=training_mode,
        question_id=str(row.get(cols["question_id"], "")),
        cfg=cfg,
    )
    record.update({
        "target_score":            get_target_score(row, cfg),
        "answer_quality":          str(row.get(cols["answer_quality"], "BASIC")).upper(),
        "evaluation_criteria_raw": str(row.get(cols["evaluation_criteria"], "")),
        "skipped":                 False,
    })
    return record


def extract_and_save(df, cfg, training_mode, cache_path, label):
    existing = []
    if cache_path.exists():
        with open(cache_path) as f:
            existing = json.load(f)
        logger.info(f"{label}: Resuming — {len(existing)} already cached.")

    cols         = cfg["dataset"]["columns"]
    already_done = len(existing)
    rows         = list(df.iterrows())[already_done:]

    if not rows:
        logger.success(f"{label}: Already complete ({len(existing)} records).")
        return existing

    logger.info(f"{label}: Processing {len(rows)} records...")
    features = list(existing)

    for i, (_, row) in enumerate(tqdm(rows, desc=label)):
        try:
            feat = process_record(row, cols, cfg, training_mode)
            if feat is None:
                features.append({
                    "skipped":                 True,
                    "target_score":            0.0,
                    "answer_quality":          "NO_RESPONSE",
                    "evaluation_criteria_raw": str(row.get(cols["evaluation_criteria"], "")),
                })
            else:
                features.append(feat)
        except Exception as e:
            logger.warning(f"Row {already_done + i} failed: {e}")
            features.append({
                "skipped":                 True,
                "target_score":            get_target_score(row, cfg),
                "answer_quality":          str(row.get(cols["answer_quality"], "BASIC")).upper(),
                "evaluation_criteria_raw": str(row.get(cols["evaluation_criteria"], "")),
            })

        if (i + 1) % 25 == 0:
            with open(cache_path, "w") as f:
                json.dump(features, f)
            logger.info(f"  Checkpoint: {len(features)} saved")

    with open(cache_path, "w") as f:
        json.dump(features, f, indent=2)

    valid = sum(1 for x in features if not x.get("skipped"))
    logger.success(f"{label}: {valid} valid records → {cache_path}")
    return features


def main():
    cfg = Config.get()
    start = datetime.now()

    logger.info("MODULE 1 — Independent Feature Extraction")
    logger.info("Loading dataset from Google Sheets...")
    train_df, test_df, _ = load_splits(cfg)
    logger.info(f"Train: {len(train_df)} | Test: {len(test_df)}")

    train_features = extract_and_save(train_df, cfg, True,  TRAIN_CACHE, "TRAIN")
    test_features  = extract_and_save(test_df,  cfg, False, TEST_CACHE,  "TEST")

    # Compute statistics for the report
    train_valid = [f for f in train_features if not f.get("skipped")]
    test_valid  = [f for f in test_features  if not f.get("skipped")]

    def feature_stats(records):
        import numpy as np
        scores = [r.get("semantic_similarity_score", 0) for r in records]
        coverage = [r.get("concept_coverage_ratio", 0) for r in records]
        reasoning = [r.get("reasoning_score", 0) for r in records]
        return {
            "avg_semantic_similarity": round(float(np.mean(scores)), 4),
            "avg_concept_coverage":    round(float(np.mean(coverage)), 4),
            "avg_reasoning_score":     round(float(np.mean(reasoning)), 4),
        }

    report = {
        "module":        "Module 1",
        "run_date":      start.isoformat(),
        "duration_sec":  round((datetime.now() - start).total_seconds(), 1),
        "train_records": {"total": len(train_features), "valid": len(train_valid),
                          "skipped": len(train_features) - len(train_valid)},
        "test_records":  {"total": len(test_features),  "valid": len(test_valid),
                          "skipped": len(test_features)  - len(test_valid)},
        "train_feature_stats": feature_stats(train_valid) if train_valid else {},
        "test_feature_stats":  feature_stats(test_valid)  if test_valid  else {},
        "output_files": {
            "train_cache": str(TRAIN_CACHE),
            "test_cache":  str(TEST_CACHE),
        },
        "status": "COMPLETE"
    }

    report_path = REPORT_DIR / "module1_extraction_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    logger.success(f"Module 1 extraction report saved: {report_path}")
    logger.success("Module 1 feature extraction: COMPLETE")
    logger.info("Next step: python tests/module2/test_module2_independent.py")


if __name__ == "__main__":
    main()
