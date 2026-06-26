"""
difficulty_scoring.py
Model 2.2 — Difficulty-Aware Scoring Model
Learns how scores shift based on difficulty using XGBoost / LightGBM.
"""
import numpy as np
from xgboost import XGBRegressor
try:
    from lightgbm import LGBMRegressor
    _HAS_LGBM = True
except ImportError:
    _HAS_LGBM = False

from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error
from loguru import logger
from src.utils.model_utils import save_model, load_model
from src.utils.config_loader import Config

MODEL_NAME = "difficulty_scoring_model"
ENCODER_NAME = "difficulty_encoder_v2"

DIFFICULTY_BONUS = {"LOW": 0.0, "MEDIUM": 0.1, "HIGH": 0.2}


def build_features(module1_output: dict, encoder: LabelEncoder) -> np.ndarray:
    diff = module1_output.get("difficulty_level", "MEDIUM").upper()
    try:
        diff_enc = int(encoder.transform([diff])[0])
    except Exception:
        diff_enc = 1
    return np.array([[
        module1_output.get("semantic_similarity_score", 0),
        module1_output.get("concept_coverage_ratio", 0),
        module1_output.get("reasoning_score", 0),
        module1_output.get("contradiction_score", 0),
        module1_output.get("grammar_score", 0),
        diff_enc,
    ]], dtype=np.float32)


def train_difficulty_model(
    module1_outputs: list[dict],
    targets: list[float],
    cfg: dict = None,
):
    if cfg is None:
        cfg = Config.get()
    save_dir = cfg["models"]["module2"]["save_dir"]
    model_type = cfg["models"]["module2"]["difficulty_model"]

    encoder = LabelEncoder()
    encoder.fit(["LOW", "MEDIUM", "HIGH"])

    X = np.vstack([build_features(o, encoder) for o in module1_outputs])
    y = np.array(targets, dtype=np.float32)

    if model_type == "lightgbm" and _HAS_LGBM:
        model = LGBMRegressor(n_estimators=100, max_depth=4, learning_rate=0.1, random_state=42)
    else:
        model = XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.1,
                             random_state=42, verbosity=0)

    model.fit(X, y)
    preds = model.predict(X)
    mae = mean_absolute_error(y, preds)
    logger.info(f"Difficulty-Aware Model — Train MAE: {mae:.4f}")

    save_model(model, save_dir, MODEL_NAME)
    save_model(encoder, save_dir, ENCODER_NAME)
    return model, encoder


def predict_difficulty_score(module1_output: dict, cfg: dict = None) -> dict:
    if cfg is None:
        cfg = Config.get()
    save_dir = cfg["models"]["module2"]["save_dir"]
    model = load_model(save_dir, MODEL_NAME)
    encoder = load_model(save_dir, ENCODER_NAME)

    X = build_features(module1_output, encoder)
    raw_score = float(model.predict(X)[0])

    # Apply a small difficulty-based bonus for harder questions
    diff = module1_output.get("difficulty_level", "MEDIUM").upper()
    bonus = DIFFICULTY_BONUS.get(diff, 0.0)
    adjusted = max(0.0, min(5.0, raw_score + bonus))

    return {"difficulty_adjusted_score": round(adjusted, 4)}
