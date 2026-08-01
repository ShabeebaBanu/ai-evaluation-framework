"""
quality_classifier.py
Model 2.3 — Answer Quality Classification Model
Labels: NO_RESPONSE | VERY_LIMITED | BASIC | GOOD | EXCELLENT
"""
import numpy as np
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report
from loguru import logger
from src.utils.model_utils import save_model, load_model
from src.utils.config_loader import Config

MODEL_NAME = "quality_classifier"
LABEL_ENC_NAME = "quality_label_encoder"
QUALITY_LABELS = ["NO_RESPONSE", "VERY_LIMITED", "BASIC", "GOOD", "EXCELLENT"]


def normalize_quality_label(value: object) -> str:
    """Map dataset quality descriptions onto the five classifier labels."""
    text = str(value or "").strip().upper().replace("-", " ")
    text = " ".join(text.split())
    if not text:
        return "BASIC"
    if "NO UNDERSTANDING" in text or "IRRELEVANT" in text or "NO RESPONSE" in text:
        return "NO_RESPONSE"
    if "VERY LIMITED" in text:
        return "VERY_LIMITED"
    if "BASIC" in text:
        return "BASIC"
    if "EXCELLENT" in text:
        return "EXCELLENT"
    if "GOOD" in text or "MODERATE" in text:
        return "GOOD"
    if text in QUALITY_LABELS:
        return text
    return "BASIC"


def build_features(module1_output: dict) -> np.ndarray:
    return np.array([[
        module1_output.get("semantic_similarity_score", 0),
        module1_output.get("concept_coverage_ratio", 0),
        module1_output.get("reasoning_score", 0),
        module1_output.get("contradiction_score", 0),
        module1_output.get("grammar_score", 0),
        module1_output.get("spelling_score", 0),
        module1_output.get("token_count", 0),
    ]], dtype=np.float32)


def train_quality_classifier(
    module1_outputs: list[dict],
    quality_labels: list[str],
    cfg: dict = None,
):
    if cfg is None:
        cfg = Config.get()
    save_dir = cfg["models"]["module2"]["save_dir"]
    model_type = cfg["models"]["module2"]["quality_model"]

    label_enc = LabelEncoder()
    label_enc.fit(QUALITY_LABELS)
    y = label_enc.transform([normalize_quality_label(q) for q in quality_labels])
    X = np.vstack([build_features(o) for o in module1_outputs])

    if model_type == "random_forest":
        model = RandomForestClassifier(n_estimators=100, random_state=42)
    else:
        model = XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.1,
                              random_state=42, verbosity=0, use_label_encoder=False,
                              eval_metric="mlogloss")

    model.fit(X, y)
    preds = model.predict(X)
    logger.info("Quality Classifier — Train Report:\n" +
                classification_report(y, preds, target_names=label_enc.classes_))

    save_model(model, save_dir, MODEL_NAME)
    save_model(label_enc, save_dir, LABEL_ENC_NAME)
    return model, label_enc


def predict_quality(module1_output: dict, cfg: dict = None) -> dict:
    if cfg is None:
        cfg = Config.get()
    save_dir = cfg["models"]["module2"]["save_dir"]
    model = load_model(save_dir, MODEL_NAME)
    label_enc = load_model(save_dir, LABEL_ENC_NAME)

    X = build_features(module1_output)
    pred_class = int(model.predict(X)[0])
    label = label_enc.inverse_transform([pred_class])[0]

    proba = model.predict_proba(X)[0] if hasattr(model, "predict_proba") else []
    confidence = float(max(proba)) if len(proba) > 0 else 1.0

    return {
        "predicted_quality": label,
        "quality_confidence": round(confidence, 4),
    }
