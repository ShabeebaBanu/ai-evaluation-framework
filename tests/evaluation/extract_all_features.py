"""
extract_all_features.py
────────────────────────────────────────────────────────────────
PHASE 1 — Run once only.

Extracts Module 1 features for all train and test records and
saves them to disk. Uses checkpointing so crashes are safe —
just rerun and it resumes from where it stopped.

Estimated time: 30-90 minutes depending on hardware.

Usage:
    python tests/evaluation/extract_all_features.py
"""

import sys
import json
import torch
from pathlib import Path
from tqdm import tqdm
from loguru import logger

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.utils.config_loader import Config
from src.utils.data_loader import load_splits, get_target_score

OUT_DIR     = Path("outputs/evaluation")
OUT_DIR.mkdir(parents=True, exist_ok=True)
TRAIN_CACHE = OUT_DIR / "train_features_cache.json"
TEST_CACHE  = OUT_DIR / "test_features_cache.json"


# def warmup_models():
#     """
#     Load every model into memory once before the extraction loop.
#     This prevents repeated cold starts which caused the 3-hour problem.
#     """
#     logger.info("Warming up all models — this loads them into RAM once...")
#     device = "GPU" if torch.cuda.is_available() else "CPU"
#     logger.info(f"Running on: {device}")

#     from src.module1.semantic_similarity import get_model
#     get_model()
#     logger.info("  SBERT loaded")

#     from src.module1.contradiction_detector import get_nli
#     get_nli()
#     logger.info("  DeBERTa NLI loaded")

#     from src.module1.preprocessor import get_nlp
#     get_nlp()
#     logger.info("  spaCy loaded")

#     from src.module1.concept_coverage import get_kw_model
#     get_kw_model()
#     logger.info("  KeyBERT loaded")

#     from src.module1.grammar_checker import get_tool
#     get_tool()
#     logger.info("  LanguageTool loaded (Java server started)")

#     logger.success("All models ready. Starting extraction...")


# def process_record(row, cols, cfg, training_mode: bool) -> dict | None:
#     """Process a single dataset row through Module 1."""
#     from src.module1.preprocessor import preprocess
#     from src.module1.grammar_checker import analyze_grammar_spelling
#     from src.module1.semantic_similarity import compute_semantic_similarity
#     from src.module1.concept_coverage import (
#         compute_concept_coverage, parse_keywords,
#         get_concepts_for_prediction
#     )
#     from src.module1.reasoning_detector import evaluate_reasoning
#     from src.module1.contradiction_detector import detect_contradictions

#     question   = str(row.get(cols["question"], ""))
#     answer     = str(row.get(cols["synthetic_answer"], ""))
#     scheme     = str(row.get(cols["scheme"], ""))
#     criteria   = str(row.get(cols["evaluation_criteria"], ""))
#     difficulty = str(row.get(cols["difficulty_level"], "MEDIUM")).upper()
#     keywords   = row.get(cols["keywords"], "")

#     if not answer.strip():
#         return None

#     pre         = preprocess(answer)
#     cleaned     = pre["cleaned_text"]
#     gs          = analyze_grammar_spelling(answer)
#     sem         = compute_semantic_similarity(cleaned, scheme)

#     if training_mode and keywords:
#         concepts = parse_keywords(keywords)
#     else:
#         concepts = get_concepts_for_prediction(question, scheme, criteria)

#     coverage      = compute_concept_coverage(cleaned, concepts)
#     reasoning     = evaluate_reasoning(cleaned, question)
#     contradiction = detect_contradictions(cleaned, scheme)

#     return {
#         "semantic_similarity_score": sem,
#         "grammar_score":             gs["grammar_score"],
#         "spelling_score":            gs["spelling_score"],
#         "concept_coverage_ratio":    coverage["concept_coverage_ratio"],
#         "concepts_present":          coverage["concepts_present"],
#         "concepts_missing":          coverage["concepts_missing"],
#         "reasoning_score":           reasoning["reasoning_score"],
#         "reasoning_quality":         reasoning["reasoning_quality"],
#         "reasoning_steps":           reasoning["reasoning_steps"],
#         "contradiction_score":       contradiction["contradiction_score"],
#         "contradiction_status":      contradiction["contradiction_status"],
#         "contradiction_details":     contradiction["contradiction_details"],
#         "difficulty_level":          difficulty,
#         "token_count":               pre["token_count"],
#         "target_score":              get_target_score(row, cfg),
#         "answer_quality":            str(
#             row.get(cols["answer_quality"], "BASIC")
#         ).upper(),
#         "evaluation_criteria_raw":   criteria,
#         "skipped":                   False,
#     }

def process_record(row, cols, cfg, training_mode: bool) -> dict | None:
    from src.module1 import analyzer
    from src.utils.data_loader import get_target_score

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
        question_id=str(row.get(cols["question_id"], "Q_SINGLE")),
        cfg=cfg,
    )
    record.update({
        "target_score": get_target_score(row, cfg),
        "answer_quality": str(row.get(cols["answer_quality"], "BASIC")).upper(),
        "evaluation_criteria_raw": str(row.get(cols["evaluation_criteria"], "")),
        "skipped": False,
    })
    return record


def extract_and_save(df, cfg, training_mode, cache_path, label):
    """Extract features with resume support."""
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

    logger.info(f"{label}: Processing {len(rows)} remaining records...")
    features = list(existing)

    for i, (_, row) in enumerate(tqdm(rows, desc=label)):
        try:
            feat = process_record(row, cols, cfg, training_mode)
            if feat is None:
                features.append({
                    "skipped":                 True,
                    "target_score":            0.0,
                    "answer_quality":          "NO_RESPONSE",
                    "evaluation_criteria_raw": str(
                        row.get(cols["evaluation_criteria"], "")
                    ),
                })
            else:
                features.append(feat)

        except Exception as e:
            logger.warning(f"Row {already_done + i} failed: {e}")
            features.append({
                "skipped":                 True,
                "target_score":            get_target_score(row, cfg),
                "answer_quality":          str(
                    row.get(cols["answer_quality"], "BASIC")
                ).upper(),
                "evaluation_criteria_raw": str(
                    row.get(cols["evaluation_criteria"], "")
                ),
            })

        # Save checkpoint every 25 records
        if (i + 1) % 25 == 0:
            with open(cache_path, "w") as f:
                json.dump(features, f)
            logger.info(f"  Checkpoint saved: {len(features)} records")

    # Final save
    with open(cache_path, "w") as f:
        json.dump(features, f, indent=2)

    valid = sum(1 for x in features if not x.get("skipped"))
    logger.success(f"{label}: Complete — {valid} valid records → {cache_path}")
    return features


def main():
    cfg = Config.get()

    logger.info("Loading dataset from Google Sheets...")
    train_df, test_df, _ = load_splits(cfg)
    logger.info(f"Train: {len(train_df)} | Test: {len(test_df)}")

    # Load all models into memory once
    # warmup_models()

    logger.info("\nSTEP 1 — Extracting training features")
    extract_and_save(train_df, cfg, True,  TRAIN_CACHE, "TRAIN")

    logger.info("\nSTEP 2 — Extracting test features")
    extract_and_save(test_df,  cfg, False, TEST_CACHE,  "TEST")

    logger.success(
        "\nFeature extraction complete.\n"
        "Next step: python tests/evaluation/incremental_training_pipeline.py"
    )


if __name__ == "__main__":
    main()