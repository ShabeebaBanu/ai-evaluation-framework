"""Supervised module artifacts and system evaluation reports."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    explained_variance_score,
    f1_score,
    max_error,
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.preprocessing import LabelEncoder

from src.module2.difficulty_scoring import DIFFICULTY_BONUS, build_features as build_difficulty_features
from src.module2.partial_credit import allocate_partial_credit
from src.module2.quality_classifier import (
    QUALITY_LABELS,
    build_features as build_quality_features,
    normalize_quality_label,
)
from src.module2.weight_learning import FEATURE_NAMES, build_feature_matrix
from src.module3.fairness_verifier import verify_fairness
from src.utils.model_utils import load_model, save_model


REPORT_DIR = Path("outputs") / "reports" / "training"
GRAPH_DIR = REPORT_DIR / "graphs"

MODULE1_MODEL_FEATURES = [
    "semantic_similarity_score",
    "concept_coverage_ratio",
    "reasoning_score",
    "contradiction_score",
    "grammar_score",
    "spelling_score",
    "language_quality_score",
    "token_count",
    "concepts_present_count",
    "concepts_partial_count",
    "concepts_missing_count",
    "difficulty_code",
    "cross_question_flag",
    "best_cross_question_score",
    "actual_question_similarity",
]

MODULE3_MODEL_FEATURES = MODULE1_MODEL_FEATURES + [
    "weight_predicted_score",
    "difficulty_adjusted_score",
    "quality_confidence",
    "predicted_quality_code",
    "concept_marks",
    "reasoning_marks",
    "explanation_marks",
    "organization_marks",
    "relevance_marks",
    "completeness_marks",
    "penalty_marks",
    "normalized_score",
    "scaled_score",
    "total_marks",
    "fairness_failure_count",
]

SYSTEM_PREDICTION_COLUMNS = [
    "module1_score_prediction",
    "module2_weight_prediction",
    "module2_difficulty_prediction",
    "module3_score_prediction",
    "system_normalized_score",
]


def train_module1_supervised_artifacts(
    train_features: list[dict[str, Any]],
    test_features: list[dict[str, Any]],
    cfg: dict,
) -> dict[str, Any]:
    """Train and save supervised Module 1 calibration artifacts."""
    save_dir = cfg["models"]["module1"]["save_dir"]
    random_state = int(cfg.get("training", {}).get("random_state", 42))

    x_train = build_module1_matrix(train_features)
    y_score_train = target_scores(train_features)
    y_quality_train = quality_targets(train_features)

    score_model = RandomForestRegressor(
        n_estimators=300,
        min_samples_leaf=2,
        random_state=random_state,
        n_jobs=-1,
    )
    score_model.fit(x_train, y_score_train)

    quality_encoder = LabelEncoder()
    quality_encoder.fit(QUALITY_LABELS)
    quality_model = RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    )
    quality_model.fit(x_train, quality_encoder.transform(y_quality_train))

    save_model(score_model, save_dir, "module1_score_calibrator")
    save_model(quality_model, save_dir, "module1_quality_classifier")
    save_model(quality_encoder, save_dir, "module1_quality_label_encoder")
    write_json(
        Path(save_dir) / "module1_supervised_feature_manifest.json",
        {
            "score_model": "module1_score_calibrator.joblib",
            "quality_model": "module1_quality_classifier.joblib",
            "feature_names": MODULE1_MODEL_FEATURES,
            "target_score": "human_score when available, otherwise ai_score",
            "target_quality": "answer_quality normalized to project quality labels",
        },
    )

    metrics = evaluate_score_quality_model(
        model_name="module1",
        train_features=train_features,
        test_features=test_features,
        score_model=score_model,
        quality_model=quality_model,
        quality_encoder=quality_encoder,
        matrix_builder=build_module1_matrix,
        graph_prefix="module1_supervised",
    )
    metrics["saved_artifacts"] = [
        str(Path(save_dir) / "module1_score_calibrator.joblib"),
        str(Path(save_dir) / "module1_quality_classifier.joblib"),
        str(Path(save_dir) / "module1_quality_label_encoder.joblib"),
        str(Path(save_dir) / "module1_supervised_feature_manifest.json"),
    ]
    write_json(REPORT_DIR / "module1_model_metrics.json", metrics)
    return metrics


def train_module3_supervised_artifacts(
    train_features: list[dict[str, Any]],
    test_features: list[dict[str, Any]],
    cfg: dict,
) -> dict[str, Any]:
    """Train and save supervised Module 3 calibration artifacts."""
    save_dir = cfg["models"]["module3"]["save_dir"]
    random_state = int(cfg.get("training", {}).get("random_state", 42))

    train_state = build_module2_state_records(train_features, cfg)
    test_state = build_module2_state_records(test_features, cfg) if test_features else []

    x_train = build_module3_matrix(train_state)
    y_score_train = target_scores(train_state)
    y_category_train = quality_targets(train_state)
    y_priority_train = np.asarray([feedback_priority_label(row) for row in train_state])

    score_model = RandomForestRegressor(
        n_estimators=300,
        min_samples_leaf=2,
        random_state=random_state,
        n_jobs=-1,
    )
    score_model.fit(x_train, y_score_train)

    category_encoder = LabelEncoder()
    category_encoder.fit(QUALITY_LABELS)
    category_model = RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    )
    category_model.fit(x_train, category_encoder.transform(y_category_train))

    priority_encoder = LabelEncoder()
    priority_encoder.fit(["HIGH_SUPPORT", "TARGETED_FEEDBACK", "LIGHT_FEEDBACK"])
    priority_model = RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    )
    priority_model.fit(x_train, priority_encoder.transform(y_priority_train))

    save_model(score_model, save_dir, "module3_score_consistency_model")
    save_model(category_model, save_dir, "module3_feedback_category_classifier")
    save_model(category_encoder, save_dir, "module3_feedback_category_encoder")
    save_model(priority_model, save_dir, "module3_feedback_priority_classifier")
    save_model(priority_encoder, save_dir, "module3_feedback_priority_encoder")
    write_json(
        Path(save_dir) / "module3_supervised_feature_manifest.json",
        {
            "score_model": "module3_score_consistency_model.joblib",
            "feedback_category_model": "module3_feedback_category_classifier.joblib",
            "feedback_priority_model": "module3_feedback_priority_classifier.joblib",
            "feature_names": MODULE3_MODEL_FEATURES,
            "note": (
                "FLAN-T5 feedback text is pretrained. These supervised artifacts "
                "calibrate feedback category, review priority, and score consistency "
                "from available human-score/quality labels."
            ),
        },
    )

    metrics = evaluate_score_quality_model(
        model_name="module3",
        train_features=train_state,
        test_features=test_state,
        score_model=score_model,
        quality_model=category_model,
        quality_encoder=category_encoder,
        matrix_builder=build_module3_matrix,
        graph_prefix="module3_supervised",
    )
    metrics["feedback_priority_classifier"] = evaluate_classifier_splits(
        train_state,
        test_state,
        priority_model,
        priority_encoder,
        build_module3_matrix,
        ["HIGH_SUPPORT", "TARGETED_FEEDBACK", "LIGHT_FEEDBACK"],
        graph_prefix="module3_feedback_priority",
    )
    metrics["saved_artifacts"] = [
        str(Path(save_dir) / "module3_score_consistency_model.joblib"),
        str(Path(save_dir) / "module3_feedback_category_classifier.joblib"),
        str(Path(save_dir) / "module3_feedback_category_encoder.joblib"),
        str(Path(save_dir) / "module3_feedback_priority_classifier.joblib"),
        str(Path(save_dir) / "module3_feedback_priority_encoder.joblib"),
        str(Path(save_dir) / "module3_supervised_feature_manifest.json"),
    ]
    write_json(REPORT_DIR / "module3_model_metrics.json", metrics)

    if train_state:
        write_predictions_csv(REPORT_DIR / "module3_train_state_predictions.csv", train_state)
    if test_state:
        write_predictions_csv(REPORT_DIR / "module3_test_state_predictions.csv", test_state)
    return metrics


def generate_system_evaluation_report(cfg: dict) -> dict[str, Any]:
    """Evaluate saved module artifacts and final system scoring batch by batch."""
    batch_size = int(cfg.get("evaluation", {}).get("batch_size", 25))
    all_records: list[dict[str, Any]] = []
    for split in ["train", "test", "predict"]:
        path = Path(f"data/processed/module1_{split}_features.json")
        if not path.exists():
            continue
        with open(path) as f:
            features = json.load(f)
        if not features:
            continue
        records = build_module2_state_records(features, cfg)
        for index, record in enumerate(records):
            record["split"] = split
            record["batch_id"] = int(index // batch_size + 1)
        all_records.extend(records)

    if not all_records:
        return {"rows": 0, "graphs": []}

    module1_score = load_model(cfg["models"]["module1"]["save_dir"], "module1_score_calibrator")
    module3_score = load_model(cfg["models"]["module3"]["save_dir"], "module3_score_consistency_model")

    for record in all_records:
        record["module1_score_prediction"] = float(module1_score.predict(build_module1_matrix([record]))[0])
        record["module2_weight_prediction"] = float(record.get("weight_predicted_score", 0.0))
        record["module2_difficulty_prediction"] = float(record.get("difficulty_adjusted_score", 0.0))
        record["module3_score_prediction"] = float(module3_score.predict(build_module3_matrix([record]))[0])
        record["system_normalized_score"] = float(record.get("normalized_score", 0.0))
        record["target_score"] = float(record.get("target_score", 0.0))
        record["true_quality"] = normalize_quality_label(record.get("answer_quality", "BASIC"))

    predictions = pd.DataFrame(all_records)
    prediction_columns = [
        column
        for column in SYSTEM_PREDICTION_COLUMNS
        if column in predictions.columns
    ]
    summary: dict[str, Any] = {
        "rows": int(len(predictions)),
        "batch_size": batch_size,
        "splits": {},
        "models": {},
        "graphs": [],
        "predictions_csv": str(REPORT_DIR / "system_predictions.csv"),
        "batch_metrics_csv": str(REPORT_DIR / "system_batch_metrics.csv"),
    }

    for split, group in predictions.groupby("split", sort=False):
        summary["splits"][split] = {
            "rows": int(len(group)),
            "score_metrics": {
                column: regression_metrics(group["target_score"].to_numpy(), group[column].to_numpy())
                for column in prediction_columns
            },
        }
        if "predicted_quality" in group.columns:
            summary["splits"][split]["quality_classifier"] = classification_metrics(
                group["true_quality"].to_numpy(),
                group["predicted_quality"].to_numpy(),
                QUALITY_LABELS,
            )

    for column in prediction_columns:
        summary["models"][column] = regression_metrics(
            predictions["target_score"].to_numpy(),
            predictions[column].to_numpy(),
        )

    batch_metrics = build_batch_metrics(predictions, prediction_columns)
    batch_metrics.to_csv(REPORT_DIR / "system_batch_metrics.csv", index=False)
    write_predictions_csv(REPORT_DIR / "system_predictions.csv", predictions.to_dict("records"))

    plot_actual_vs_predicted(
        predictions,
        "system_normalized_score",
        "System: Human Score vs Predicted Score",
        GRAPH_DIR / "system_actual_vs_predicted.png",
    )
    summary["graphs"].append(str(GRAPH_DIR / "system_actual_vs_predicted.png"))

    plot_residual_distribution(
        predictions,
        "system_normalized_score",
        "System Residual Distribution",
        GRAPH_DIR / "system_residual_distribution.png",
    )
    summary["graphs"].append(str(GRAPH_DIR / "system_residual_distribution.png"))

    plot_score_distribution_comparison(
        predictions,
        "system_normalized_score",
        GRAPH_DIR / "system_score_distribution_comparison.png",
    )
    summary["graphs"].append(str(GRAPH_DIR / "system_score_distribution_comparison.png"))

    plot_batch_regression_metrics(
        batch_metrics,
        GRAPH_DIR / "system_batch_regression_metrics.png",
    )
    summary["graphs"].append(str(GRAPH_DIR / "system_batch_regression_metrics.png"))

    plot_batch_accuracy_metrics(
        batch_metrics,
        GRAPH_DIR / "system_batch_accuracy_metrics.png",
    )
    summary["graphs"].append(str(GRAPH_DIR / "system_batch_accuracy_metrics.png"))

    if "predicted_quality" in predictions.columns:
        plot_confusion_matrix(
            predictions["true_quality"],
            predictions["predicted_quality"],
            QUALITY_LABELS,
            "System Quality Confusion Matrix",
            GRAPH_DIR / "system_quality_confusion_matrix.png",
        )
        summary["graphs"].append(str(GRAPH_DIR / "system_quality_confusion_matrix.png"))

    write_json(REPORT_DIR / "system_evaluation.json", summary)
    return summary


def build_module2_state_records(features: list[dict[str, Any]], cfg: dict) -> list[dict[str, Any]]:
    """Attach Module 2 outputs and fairness status to Module 1 feature records."""
    if not features:
        return []

    save_dir = cfg["models"]["module2"]["save_dir"]
    weight_model = load_model(save_dir, "weight_learning_model")
    weight_encoder = load_model(save_dir, "difficulty_encoder")
    difficulty_model = load_model(save_dir, "difficulty_scoring_model")
    difficulty_encoder = load_model(save_dir, "difficulty_encoder_v2")
    quality_model = load_model(save_dir, "quality_classifier")
    quality_encoder = load_model(save_dir, "quality_label_encoder")

    weight_x = build_feature_matrix(features, weight_encoder)
    weight_preds = np.asarray(weight_model.predict(weight_x), dtype=float)
    difficulty_x = np.vstack([build_difficulty_features(item, difficulty_encoder) for item in features])
    difficulty_raw_preds = np.asarray(difficulty_model.predict(difficulty_x), dtype=float)
    quality_x = np.vstack([build_quality_features(item) for item in features])
    quality_pred_ids = quality_model.predict(quality_x).astype(int)
    quality_preds = quality_encoder.inverse_transform(quality_pred_ids)
    quality_proba = quality_model.predict_proba(quality_x) if hasattr(quality_model, "predict_proba") else None

    weight_importances = {}
    if hasattr(weight_model, "feature_importances_"):
        weight_importances = dict(zip(FEATURE_NAMES, weight_model.feature_importances_.tolist()))

    records = []
    for index, feature in enumerate(features):
        difficulty = str(feature.get("difficulty_level", "MEDIUM")).upper()
        difficulty_bonus = DIFFICULTY_BONUS.get(difficulty, DIFFICULTY_BONUS.get(_difficulty_bucket(difficulty), 0.0))
        difficulty_score = max(0.0, min(5.0, float(difficulty_raw_preds[index]) + difficulty_bonus))
        weight_score = max(0.0, min(5.0, float(weight_preds[index])))
        quality_confidence = (
            float(np.max(quality_proba[index]))
            if quality_proba is not None and len(quality_proba[index]) > 0
            else 1.0
        )
        weight_output = {
            "weight_predicted_score": round(weight_score, 4),
            "learned_feature_weights": weight_importances,
        }
        difficulty_output = {"difficulty_adjusted_score": round(difficulty_score, 4)}
        quality_output = {
            "predicted_quality": str(quality_preds[index]),
            "quality_confidence": round(quality_confidence, 4),
        }
        criteria = feature.get("evaluation_criteria_raw") or feature.get("evaltion_criteria") or feature.get("evaluation_criteria") or "{}"
        credit_output = allocate_partial_credit(
            feature,
            weight_output,
            difficulty_output,
            quality_output,
            criteria,
        )
        fairness = verify_fairness(feature, {**quality_output, **credit_output})
        record = {
            **feature,
            **weight_output,
            **difficulty_output,
            **quality_output,
            **credit_output,
            "true_quality": normalize_quality_label(feature.get("answer_quality", "BASIC")),
            "fairness_status": fairness["fairness_status"],
            "fairness_failure_count": sum(
                1 for item in fairness["fairness_report"] if not item.get("passed", False)
            ),
        }
        records.append(record)
    return records


def evaluate_score_quality_model(
    model_name: str,
    train_features: list[dict[str, Any]],
    test_features: list[dict[str, Any]],
    score_model: Any,
    quality_model: Any,
    quality_encoder: LabelEncoder,
    matrix_builder,
    graph_prefix: str,
) -> dict[str, Any]:
    summary: dict[str, Any] = {"splits": {}, "graphs": []}
    prediction_frames = []
    for split, features in [("train", train_features), ("test", test_features)]:
        if not features:
            continue
        x = matrix_builder(features)
        y_score = target_scores(features)
        y_score_pred = np.asarray(score_model.predict(x), dtype=float)
        y_quality = quality_targets(features)
        y_quality_pred = quality_encoder.inverse_transform(quality_model.predict(x).astype(int))
        summary["splits"][split] = {
            "rows": int(len(features)),
            "score_regressor": regression_metrics(y_score, y_score_pred),
            "quality_classifier": classification_metrics(y_quality, y_quality_pred, QUALITY_LABELS),
        }
        prediction_frames.append(
            pd.DataFrame(
                {
                    "split": split,
                    "target_score": y_score,
                    "predicted_score": y_score_pred,
                    "true_quality": y_quality,
                    "predicted_quality": y_quality_pred,
                }
            )
        )

    if prediction_frames:
        predictions = pd.concat(prediction_frames, ignore_index=True)
        plot_actual_vs_predicted(
            predictions,
            "predicted_score",
            f"{model_name.title()} Score Calibrator: Actual vs Predicted",
            GRAPH_DIR / f"{graph_prefix}_actual_vs_predicted.png",
        )
        summary["graphs"].append(str(GRAPH_DIR / f"{graph_prefix}_actual_vs_predicted.png"))
        plot_residual_distribution(
            predictions,
            "predicted_score",
            f"{model_name.title()} Score Calibrator Residuals",
            GRAPH_DIR / f"{graph_prefix}_residuals.png",
        )
        summary["graphs"].append(str(GRAPH_DIR / f"{graph_prefix}_residuals.png"))
        plot_confusion_matrix(
            predictions["true_quality"],
            predictions["predicted_quality"],
            QUALITY_LABELS,
            f"{model_name.title()} Quality Confusion Matrix",
            GRAPH_DIR / f"{graph_prefix}_quality_confusion_matrix.png",
        )
        summary["graphs"].append(str(GRAPH_DIR / f"{graph_prefix}_quality_confusion_matrix.png"))

    plot_feature_importance(
        score_model,
        MODULE3_MODEL_FEATURES if graph_prefix.startswith("module3") else MODULE1_MODEL_FEATURES,
        f"{model_name.title()} Score Feature Importance",
        GRAPH_DIR / f"{graph_prefix}_score_feature_importance.png",
    )
    summary["graphs"].append(str(GRAPH_DIR / f"{graph_prefix}_score_feature_importance.png"))
    return summary


def evaluate_classifier_splits(
    train_features: list[dict[str, Any]],
    test_features: list[dict[str, Any]],
    model: Any,
    encoder: LabelEncoder,
    matrix_builder,
    labels: list[str],
    graph_prefix: str,
) -> dict[str, Any]:
    summary: dict[str, Any] = {"splits": {}, "graphs": []}
    prediction_frames = []
    for split, features in [("train", train_features), ("test", test_features)]:
        if not features:
            continue
        x = matrix_builder(features)
        y_true = np.asarray([feedback_priority_label(row) for row in features])
        y_pred = encoder.inverse_transform(model.predict(x).astype(int))
        summary["splits"][split] = classification_metrics(y_true, y_pred, labels)
        prediction_frames.append(pd.DataFrame({"split": split, "true": y_true, "predicted": y_pred}))

    if prediction_frames:
        predictions = pd.concat(prediction_frames, ignore_index=True)
        preferred = predictions[predictions["split"] == "test"]
        if preferred.empty:
            preferred = predictions
        plot_confusion_matrix(
            preferred["true"],
            preferred["predicted"],
            labels,
            "Module 3 Feedback Priority Confusion Matrix",
            GRAPH_DIR / f"{graph_prefix}_confusion_matrix.png",
        )
        summary["graphs"].append(str(GRAPH_DIR / f"{graph_prefix}_confusion_matrix.png"))
    return summary


def build_module1_matrix(records: list[dict[str, Any]]) -> np.ndarray:
    rows = []
    for record in records:
        rows.append(
            [
                number(record.get("semantic_similarity_score")),
                number(record.get("concept_coverage_ratio")),
                number(record.get("reasoning_score")),
                number(record.get("contradiction_score")),
                number(record.get("grammar_score")),
                number(record.get("spelling_score")),
                number(record.get("language_quality_score")),
                number(record.get("token_count")),
                count_items(record.get("concepts_present")),
                count_items(record.get("concepts_partial")),
                count_items(record.get("concepts_missing")),
                difficulty_code(record.get("difficulty_level")),
                1.0 if bool(record.get("cross_question_flag")) else 0.0,
                number(record.get("best_cross_question_score")),
                number(record.get("actual_question_similarity")),
            ]
        )
    return np.asarray(rows, dtype=np.float32)


def build_module3_matrix(records: list[dict[str, Any]]) -> np.ndarray:
    rows = []
    for record in records:
        base = build_module1_matrix([record])[0].tolist()
        rows.append(
            base
            + [
                number(record.get("weight_predicted_score")),
                number(record.get("difficulty_adjusted_score")),
                number(record.get("quality_confidence")),
                quality_code(record.get("predicted_quality")),
                number(record.get("concept_marks")),
                number(record.get("reasoning_marks")),
                number(record.get("explanation_marks")),
                number(record.get("organization_marks")),
                number(record.get("relevance_marks")),
                number(record.get("completeness_marks")),
                number(record.get("penalty_marks")),
                number(record.get("normalized_score")),
                number(record.get("scaled_score")),
                number(record.get("total_marks")),
                number(record.get("fairness_failure_count")),
            ]
        )
    return np.asarray(rows, dtype=np.float32)


def target_scores(records: list[dict[str, Any]]) -> np.ndarray:
    return np.asarray([number(record.get("target_score")) for record in records], dtype=float)


def quality_targets(records: list[dict[str, Any]]) -> np.ndarray:
    return np.asarray([normalize_quality_label(record.get("answer_quality", "BASIC")) for record in records])


def feedback_priority_label(record: dict[str, Any]) -> str:
    target = number(record.get("target_score"))
    quality = normalize_quality_label(record.get("answer_quality", "BASIC"))
    if target <= 1.5 or quality in {"NO_RESPONSE", "VERY_LIMITED"}:
        return "HIGH_SUPPORT"
    if target >= 4.0 or quality == "EXCELLENT":
        return "LIGHT_FEEDBACK"
    return "TARGETED_FEEDBACK"


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mse = float(mean_squared_error(y_true, y_pred))
    absolute_errors = np.abs(y_true - y_pred)
    return {
        "mse": round(mse, 4),
        "rmse": round(float(np.sqrt(mse)), 4),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "median_absolute_error": round(float(median_absolute_error(y_true, y_pred)), 4),
        "max_error": round(float(max_error(y_true, y_pred)), 4),
        "r2": round(float(r2_score(y_true, y_pred)), 4) if len(y_true) > 1 else 0.0,
        "explained_variance": (
            round(float(explained_variance_score(y_true, y_pred)), 4)
            if len(y_true) > 1
            else 0.0
        ),
        "pearson_correlation": pearson_correlation(y_true, y_pred),
        "within_0_25": round(float(np.mean(absolute_errors <= 0.25)), 4),
        "within_0_5": round(float(np.mean(absolute_errors <= 0.5)), 4),
        "within_1_0": round(float(np.mean(absolute_errors <= 1.0)), 4),
        "prediction_mean": round(float(np.mean(y_pred)), 4),
        "target_mean": round(float(np.mean(y_true)), 4),
    }


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, labels: list[str]) -> dict[str, Any]:
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "macro_precision": round(
            float(precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
            4,
        ),
        "macro_recall": round(
            float(recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
            4,
        ),
        "macro_f1": round(
            float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
            4,
        ),
        "weighted_f1": round(
            float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
            4,
        ),
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=labels,
            zero_division=0,
            output_dict=True,
        ),
    }


def build_batch_metrics(predictions: pd.DataFrame, prediction_columns: list[str]) -> pd.DataFrame:
    rows = []
    for (split, batch_id), group in predictions.groupby(["split", "batch_id"], sort=False):
        for column in prediction_columns:
            metrics = regression_metrics(group["target_score"].to_numpy(), group[column].to_numpy())
            rows.append(
                {
                    "split": split,
                    "batch_id": int(batch_id),
                    "model": column,
                    "rows": int(len(group)),
                    **metrics,
                }
            )
    return pd.DataFrame(rows)


def write_predictions_csv(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not records:
        return
    keep_columns = [
        "split",
        "batch_id",
        "row_id",
        "question_id",
        "target_score",
        "system_normalized_score",
        "module1_score_prediction",
        "module2_weight_prediction",
        "module2_difficulty_prediction",
        "module3_score_prediction",
        "normalized_score",
        "scaled_score",
        "total_marks",
        "true_quality",
        "predicted_quality",
        "quality_confidence",
        "fairness_status",
        "fairness_failure_count",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keep_columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)


def number(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    try:
        if pd.isna(value):
            return default
    except (TypeError, ValueError):
        pass
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def count_items(value: Any) -> float:
    if isinstance(value, list):
        return float(len(value))
    text = str(value or "").strip()
    if not text:
        return 0.0
    return float(len([part for part in text.split("; ") if part.strip()]))


def difficulty_code(value: Any) -> float:
    return {"EASY": 0.0, "LOW": 0.0, "MEDIUM": 1.0, "HARD": 2.0, "HIGH": 2.0}.get(
        _difficulty_bucket(str(value or "").upper()),
        1.0,
    )


def _difficulty_bucket(value: str) -> str:
    text = str(value or "").upper()
    if "EASY" in text or "LOW" in text:
        return "LOW"
    if "HARD" in text or "HIGH" in text:
        return "HIGH"
    return "MEDIUM"


def quality_code(value: Any) -> float:
    label = normalize_quality_label(value)
    return float(QUALITY_LABELS.index(label)) if label in QUALITY_LABELS else 2.0


def pearson_correlation(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) <= 1 or np.std(y_true) == 0 or np.std(y_pred) == 0:
        return 0.0
    return round(float(np.corrcoef(y_true, y_pred)[0, 1]), 4)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(json_safe(payload), f, indent=2)


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return value


def save_plot(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()


def plot_actual_vs_predicted(dataframe: pd.DataFrame, pred_column: str, title: str, path: Path) -> None:
    plt.figure(figsize=(7, 6))
    sns.scatterplot(data=dataframe, x="target_score", y=pred_column, hue="split", alpha=0.7)
    lower = float(min(dataframe["target_score"].min(), dataframe[pred_column].min()))
    upper = float(max(dataframe["target_score"].max(), dataframe[pred_column].max()))
    plt.plot([lower, upper], [lower, upper], color="#111827", linestyle="--", linewidth=1)
    plt.title(title)
    plt.xlabel("Human Score")
    plt.ylabel("Predicted Score")
    save_plot(path)


def plot_residual_distribution(dataframe: pd.DataFrame, pred_column: str, title: str, path: Path) -> None:
    residuals = dataframe["target_score"] - dataframe[pred_column]
    plt.figure(figsize=(8, 5))
    sns.histplot(residuals, bins=24, kde=True, color="#2563eb")
    plt.axvline(0, color="#111827", linestyle="--", linewidth=1)
    plt.title(title)
    plt.xlabel("Human Score - Predicted Score")
    plt.ylabel("Rows")
    save_plot(path)


def plot_score_distribution_comparison(dataframe: pd.DataFrame, pred_column: str, path: Path) -> None:
    plot_df = dataframe[["target_score", pred_column]].rename(columns={pred_column: "predicted_score"})
    melted = plot_df.melt(var_name="series", value_name="score")
    plt.figure(figsize=(8, 5))
    sns.histplot(data=melted, x="score", hue="series", bins=20, kde=True, element="step")
    plt.title("Human vs System Score Distribution")
    plt.xlabel("Score")
    plt.ylabel("Rows")
    save_plot(path)


def plot_batch_regression_metrics(batch_metrics: pd.DataFrame, path: Path) -> None:
    system = batch_metrics[batch_metrics["model"] == "system_normalized_score"].copy()
    if system.empty:
        return
    melted = system.melt(
        id_vars=["split", "batch_id"],
        value_vars=["mse", "rmse", "mae"],
        var_name="metric",
        value_name="value",
    )
    plt.figure(figsize=(10, 5))
    sns.lineplot(data=melted, x="batch_id", y="value", hue="metric", style="split", marker="o")
    plt.title("System Batch Metrics: MSE, RMSE, MAE")
    plt.xlabel("Batch")
    plt.ylabel("Metric Value")
    save_plot(path)


def plot_batch_accuracy_metrics(batch_metrics: pd.DataFrame, path: Path) -> None:
    system = batch_metrics[batch_metrics["model"] == "system_normalized_score"].copy()
    if system.empty:
        return
    melted = system.melt(
        id_vars=["split", "batch_id"],
        value_vars=["r2", "within_0_5", "within_1_0"],
        var_name="metric",
        value_name="value",
    )
    plt.figure(figsize=(10, 5))
    sns.lineplot(data=melted, x="batch_id", y="value", hue="metric", style="split", marker="o")
    plt.title("System Batch Metrics: R2 and Tolerance Accuracy")
    plt.xlabel("Batch")
    plt.ylabel("Metric Value")
    save_plot(path)


def plot_confusion_matrix(y_true: Any, y_pred: Any, labels: list[str], title: str, path: Path) -> None:
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    plt.figure(figsize=(8, 6))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.xticks(rotation=25, ha="right")
    plt.yticks(rotation=0)
    save_plot(path)


def plot_feature_importance(model: Any, feature_names: list[str], title: str, path: Path) -> None:
    importances = getattr(model, "feature_importances_", None)
    if importances is None:
        importances = np.zeros(len(feature_names), dtype=float)
    data = (
        pd.DataFrame({"feature": feature_names, "importance": np.asarray(importances, dtype=float)})
        .sort_values("importance", ascending=False)
        .head(20)
    )
    plt.figure(figsize=(9, 6))
    sns.barplot(data=data, x="importance", y="feature", color="#2563eb")
    plt.title(title)
    plt.xlabel("Importance")
    plt.ylabel("")
    save_plot(path)
