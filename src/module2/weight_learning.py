"""
weight_learning.py
Model 2.1 — Weight Learning Model
Learns how human examiners weight answer features using XGBoost / Random Forest.
"""
import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, r2_score
from loguru import logger
from src.utils.model_utils import save_model, load_model, model_exists
from src.utils.config_loader import Config

MODEL_NAME = "weight_learning_model"
LABEL_ENCODER_NAME = "difficulty_encoder"


def _encode_difficulty(difficulty_level: str, encoder: LabelEncoder) -> int:
    try:
        return int(encoder.transform([difficulty_level.upper()])[0])
    except Exception:
        return 1  # default to MEDIUM


def build_feature_matrix(records: list[dict], encoder: LabelEncoder) -> np.ndarray:
    """Build feature matrix from Module 1 outputs."""
    rows = []
    for r in records:
        rows.append([
            r.get("semantic_similarity_score", 0),
            r.get("concept_coverage_ratio", 0),
            r.get("reasoning_score", 0),
            r.get("contradiction_score", 0),
            r.get("grammar_score", 0),
            r.get("spelling_score", 0),
            _encode_difficulty(r.get("difficulty_level", "MEDIUM"), encoder),
            r.get("token_count", 0),
        ])
    return np.array(rows, dtype=np.float32)


FEATURE_NAMES = [
    "semantic_similarity_score",
    "concept_coverage_ratio",
    "reasoning_score",
    "contradiction_score",
    "grammar_score",
    "spelling_score",
    "difficulty_encoded",
    "token_count",
]


def train_weight_model(
    module1_outputs: list[dict],
    targets: list[float],
    cfg: dict = None,
):
    """
    Train the weight learning model.
    Args:
        module1_outputs: list of Module 1 output dicts.
        targets:         list of human/ai scores (0-5 range).
        cfg:             config dict.
    Returns:
        (trained_model, label_encoder)
    """
    if cfg is None:
        cfg = Config.get()

    save_dir = cfg["models"]["module2"]["save_dir"]
    model_type = cfg["models"]["module2"]["weight_model"]

    # Fit difficulty encoder
    encoder = LabelEncoder()
    encoder.fit(["LOW", "MEDIUM", "HIGH"])

    X = build_feature_matrix(module1_outputs, encoder)
    y = np.array(targets, dtype=np.float32)

    existing_model = None
    if model_exists(save_dir, MODEL_NAME):
        try:
            existing_model = load_model(save_dir, MODEL_NAME)
            logger.info("Loaded existing weight model for warm start.")
        except Exception:
            existing_model = None

    if model_type == "random_forest":
        if existing_model and isinstance(existing_model, RandomForestRegressor):
            # Warm start — add more trees to existing forest
            existing_model.n_estimators += 50
            existing_model.warm_start = True
            model = existing_model
        else:
            model = RandomForestRegressor(
                n_estimators=100, random_state=42, warm_start=True
            )
    else:
        # XGBoost — retrain with accumulated data each round
        # This is correct behaviour — XGBoost sees all accumulated data
        model = XGBRegressor(
            n_estimators=100, max_depth=4, learning_rate=0.1,
            random_state=42, verbosity=0
        )

    model.fit(X, y)

    # Evaluate on training set (quick sanity check)
    preds = model.predict(X)
    mae = mean_absolute_error(y, preds)
    r2 = r2_score(y, preds)
    logger.info(f"Weight Learning Model — Train MAE: {mae:.4f}, R2: {r2:.4f}")

    save_model(model, save_dir, MODEL_NAME)
    save_model(encoder, save_dir, LABEL_ENCODER_NAME)

    return model, encoder


def predict_weights(module1_output: dict, cfg: dict = None) -> dict:
    """
    Predict a human-aligned score and return feature weights.
    Returns: {predicted_score, feature_importances}
    """
    if cfg is None:
        cfg = Config.get()
    save_dir = cfg["models"]["module2"]["save_dir"]

    model = load_model(save_dir, MODEL_NAME)
    encoder = load_model(save_dir, LABEL_ENCODER_NAME)

    X = build_feature_matrix([module1_output], encoder)
    score = float(model.predict(X)[0])
    score = max(0.0, min(5.0, score))  # clamp to 0-5

    # Feature importances (if available)
    importances = {}
    if hasattr(model, "feature_importances_"):
        importances = dict(zip(FEATURE_NAMES, model.feature_importances_.tolist()))

    return {
        "weight_predicted_score": round(score, 4),
        "learned_feature_weights": importances,
    }
