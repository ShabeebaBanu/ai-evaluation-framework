"""
scorer.py
Module 2 entry point — orchestrates weight learning, difficulty scoring,
quality classification, and partial credit allocation.
"""
from loguru import logger
from src.module2.weight_learning import predict_weights
from src.module2.difficulty_scoring import predict_difficulty_score
from src.module2.quality_classifier import predict_quality
from src.module2.partial_credit import allocate_partial_credit
from src.utils.config_loader import Config


def score(
    module1_output: dict,
    evaluation_criteria_raw,
    cfg: dict = None,
) -> dict:
    """
    Full Module 2 scoring pipeline.

    Args:
        module1_output:          Output dict from Module 1.
        evaluation_criteria_raw: Raw JSON string from dataset.
        cfg:                     Config dict.

    Returns:
        Module 2 output dict.
    """
    if cfg is None:
        cfg = Config.get()

    logger.debug("Module 2: Scoring in progress...")

    # 2.1 Weight Learning
    weight_out = predict_weights(module1_output, cfg)

    # 2.2 Difficulty-Aware Score
    diff_out = predict_difficulty_score(module1_output, cfg)

    # 2.3 Answer Quality Classification
    quality_out = predict_quality(module1_output, cfg)

    # 2.4 Partial Credit Allocation
    credit_out = allocate_partial_credit(
        module1_output, weight_out, diff_out, quality_out, evaluation_criteria_raw
    )

    result = {
        **quality_out,
        **credit_out,
        "weight_predicted_score": weight_out["weight_predicted_score"],
        "learned_feature_weights": weight_out["learned_feature_weights"],
        "difficulty_adjusted_score": diff_out["difficulty_adjusted_score"],
    }

    logger.debug(f"Module 2 complete: score={credit_out['score_display']}, quality={quality_out['predicted_quality']}")
    return result
