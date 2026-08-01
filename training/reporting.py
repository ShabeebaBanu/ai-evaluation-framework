"""Training metrics and graph generation helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    explained_variance_score,
    max_error,
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
)

from src.module2.difficulty_scoring import build_features as build_difficulty_features
from src.module2.quality_classifier import (
    QUALITY_LABELS,
    build_features as build_quality_features,
    normalize_quality_label,
)
from src.module2.weight_learning import FEATURE_NAMES, build_feature_matrix
from src.utils.data_loader import get_target_score


REPORT_DIR = Path("outputs") / "reports" / "training"
GRAPH_DIR = REPORT_DIR / "graphs"
DIFFICULTY_FEATURE_NAMES = [
    "semantic_similarity_score",
    "concept_coverage_ratio",
    "reasoning_score",
    "contradiction_score",
    "grammar_score",
    "difficulty_encoded",
]
MODULE1_FEATURE_COLUMNS = [
    "semantic_similarity_score",
    "concept_coverage_ratio",
    "reasoning_score",
    "contradiction_score",
    "grammar_score",
    "spelling_score",
    "language_quality_score",
    "token_count",
    "target_score",
]


def generate_dataset_report(dataframe: pd.DataFrame, cfg: dict) -> dict[str, Any]:
    """Save dataset overview graphs and return summary stats."""
    _ensure_dirs()
    cols = cfg["dataset"]["columns"]
    df = dataframe.copy()
    score_values = _target_scores(df, cfg)
    answer_col = cols.get("synthetic_answer", "synthetic_answer")
    quality_col = cols.get("answer_quality", "answer_quality")
    difficulty_col = cols.get("difficulty_level", "difficulty_level")
    question_col = cols.get("question_id", "question_id")

    summary: dict[str, Any] = {
        "rows": int(len(df)),
        "columns": list(df.columns),
        "question_count": int(df[question_col].nunique()) if question_col in df.columns else 0,
        "target_score": _series_summary(score_values),
        "graphs": [],
    }

    if "_split" in df.columns:
        split_counts = df["_split"].value_counts().sort_index()
        summary["split_counts"] = {str(key): int(value) for key, value in split_counts.items()}
        _bar_plot(
            split_counts,
            "Dataset Split Counts",
            "Split",
            "Rows",
            GRAPH_DIR / "dataset_split_counts.png",
        )
        summary["graphs"].append(str(GRAPH_DIR / "dataset_split_counts.png"))

    _hist_plot(
        score_values.dropna(),
        "Target Score Distribution",
        "Score",
        GRAPH_DIR / "dataset_target_score_distribution.png",
    )
    summary["graphs"].append(str(GRAPH_DIR / "dataset_target_score_distribution.png"))

    if quality_col in df.columns:
        quality_counts = df[quality_col].map(normalize_quality_label).value_counts().reindex(QUALITY_LABELS, fill_value=0)
        summary["quality_counts"] = {str(key): int(value) for key, value in quality_counts.items()}
        _bar_plot(
            quality_counts,
            "Answer Quality Distribution",
            "Quality",
            "Rows",
            GRAPH_DIR / "dataset_quality_distribution.png",
        )
        summary["graphs"].append(str(GRAPH_DIR / "dataset_quality_distribution.png"))

    if difficulty_col in df.columns:
        difficulty_counts = df[difficulty_col].astype(str).str.upper().value_counts().sort_index()
        summary["difficulty_counts"] = {str(key): int(value) for key, value in difficulty_counts.items()}
        _bar_plot(
            difficulty_counts,
            "Difficulty Distribution",
            "Difficulty",
            "Rows",
            GRAPH_DIR / "dataset_difficulty_distribution.png",
        )
        summary["graphs"].append(str(GRAPH_DIR / "dataset_difficulty_distribution.png"))

    if answer_col in df.columns:
        answer_lengths = df[answer_col].fillna("").astype(str).str.split().str.len()
        summary["answer_word_count"] = _series_summary(answer_lengths)
        plot_df = pd.DataFrame({"answer_word_count": answer_lengths, "target_score": score_values})
        _scatter_plot(
            plot_df,
            "answer_word_count",
            "target_score",
            "Answer Length vs Target Score",
            "Answer Word Count",
            "Target Score",
            GRAPH_DIR / "dataset_answer_length_vs_score.png",
        )
        summary["graphs"].append(str(GRAPH_DIR / "dataset_answer_length_vs_score.png"))

    _write_json(REPORT_DIR / "dataset_summary.json", summary)
    return summary


def generate_module1_report(
    train_features: list[dict[str, Any]],
    test_features: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Save Module 1 feature graphs and return summary stats."""
    _ensure_dirs()
    frames = []
    if train_features:
        frames.append(pd.DataFrame(train_features).assign(split="train"))
    if test_features:
        frames.append(pd.DataFrame(test_features).assign(split="test"))
    if not frames:
        return {"rows": 0, "graphs": []}

    df = pd.concat(frames, ignore_index=True)
    numeric = _numeric_feature_frame(df, MODULE1_FEATURE_COLUMNS)
    summary: dict[str, Any] = {
        "rows": int(len(df)),
        "train_rows": int((df["split"] == "train").sum()),
        "test_rows": int((df["split"] == "test").sum()),
        "feature_summaries": {
            column: _series_summary(numeric[column])
            for column in numeric.columns
        },
        "graphs": [],
    }

    _feature_hist_grid(
        numeric,
        [column for column in MODULE1_FEATURE_COLUMNS if column in numeric.columns],
        GRAPH_DIR / "module1_feature_distributions.png",
    )
    summary["graphs"].append(str(GRAPH_DIR / "module1_feature_distributions.png"))

    if len(numeric.columns) >= 2:
        _correlation_heatmap(
            numeric,
            GRAPH_DIR / "module1_feature_correlation.png",
        )
        summary["graphs"].append(str(GRAPH_DIR / "module1_feature_correlation.png"))

    if {"concept_coverage_ratio", "target_score"}.issubset(numeric.columns):
        _scatter_plot(
            numeric,
            "concept_coverage_ratio",
            "target_score",
            "Concept Coverage vs Target Score",
            "Concept Coverage Ratio",
            "Target Score",
            GRAPH_DIR / "module1_concept_coverage_vs_score.png",
        )
        summary["graphs"].append(str(GRAPH_DIR / "module1_concept_coverage_vs_score.png"))

    _write_json(REPORT_DIR / "module1_feature_summary.json", summary)
    return summary


def generate_module2_report(
    train_features: list[dict[str, Any]],
    test_features: list[dict[str, Any]] | None,
    weight_model: Any,
    weight_encoder: Any,
    difficulty_model: Any,
    difficulty_encoder: Any,
    quality_model: Any,
    quality_label_encoder: Any,
) -> dict[str, Any]:
    """Evaluate trained Module 2 models and save graphs/metrics."""
    _ensure_dirs()
    split_features = {"train": train_features}
    if test_features:
        split_features["test"] = test_features

    summary: dict[str, Any] = {"splits": {}, "graphs": []}
    prediction_frames = []
    quality_frames = []

    for split_name, features in split_features.items():
        if not features:
            continue
        y_true = np.asarray([float(item.get("target_score", 0.0)) for item in features], dtype=float)

        weight_preds = np.asarray(weight_model.predict(build_feature_matrix(features, weight_encoder)), dtype=float)
        difficulty_x = np.vstack([build_difficulty_features(item, difficulty_encoder) for item in features])
        difficulty_preds = np.asarray(difficulty_model.predict(difficulty_x), dtype=float)

        quality_x = np.vstack([build_quality_features(item) for item in features])
        quality_pred_ids = quality_model.predict(quality_x).astype(int)
        quality_preds = quality_label_encoder.inverse_transform(quality_pred_ids)
        quality_true = np.asarray([normalize_quality_label(item.get("answer_quality", "BASIC")) for item in features])

        summary["splits"][split_name] = {
            "rows": int(len(features)),
            "weight_model": _regression_metrics(y_true, weight_preds),
            "difficulty_model": _regression_metrics(y_true, difficulty_preds),
            "quality_classifier": {
                "accuracy": round(float(accuracy_score(quality_true, quality_preds)), 4),
                "balanced_accuracy": round(
                    float(balanced_accuracy_score(quality_true, quality_preds)),
                    4,
                ),
                "classification_report": classification_report(
                    quality_true,
                    quality_preds,
                    labels=QUALITY_LABELS,
                    zero_division=0,
                    output_dict=True,
                ),
            },
        }

        prediction_frames.append(
            pd.DataFrame(
                {
                    "split": split_name,
                    "target_score": y_true,
                    "weight_prediction": weight_preds,
                    "difficulty_prediction": difficulty_preds,
                }
            )
        )
        quality_frames.append(
            pd.DataFrame(
                {
                    "split": split_name,
                    "true_quality": quality_true,
                    "predicted_quality": quality_preds,
                }
            )
        )

    if prediction_frames:
        predictions = pd.concat(prediction_frames, ignore_index=True)
        _prediction_scatter(
            predictions,
            "weight_prediction",
            "Weight Model: Actual vs Predicted",
            GRAPH_DIR / "module2_weight_actual_vs_predicted.png",
        )
        summary["graphs"].append(str(GRAPH_DIR / "module2_weight_actual_vs_predicted.png"))
        _prediction_scatter(
            predictions,
            "difficulty_prediction",
            "Difficulty Model: Actual vs Predicted",
            GRAPH_DIR / "module2_difficulty_actual_vs_predicted.png",
        )
        summary["graphs"].append(str(GRAPH_DIR / "module2_difficulty_actual_vs_predicted.png"))
        _residual_plot(
            predictions,
            GRAPH_DIR / "module2_prediction_residuals.png",
        )
        summary["graphs"].append(str(GRAPH_DIR / "module2_prediction_residuals.png"))

    _feature_importance_plot(
        weight_model,
        FEATURE_NAMES,
        "Weight Model Feature Importance",
        GRAPH_DIR / "module2_weight_feature_importance.png",
    )
    summary["graphs"].append(str(GRAPH_DIR / "module2_weight_feature_importance.png"))

    _feature_importance_plot(
        difficulty_model,
        DIFFICULTY_FEATURE_NAMES,
        "Difficulty Model Feature Importance",
        GRAPH_DIR / "module2_difficulty_feature_importance.png",
    )
    summary["graphs"].append(str(GRAPH_DIR / "module2_difficulty_feature_importance.png"))

    if quality_frames:
        quality = pd.concat(quality_frames, ignore_index=True)
        preferred_split = "test" if "test" in set(quality["split"]) else "train"
        selected = quality[quality["split"] == preferred_split]
        _quality_confusion_matrix(
            selected["true_quality"],
            selected["predicted_quality"],
            preferred_split,
            GRAPH_DIR / "module2_quality_confusion_matrix.png",
        )
        summary["graphs"].append(str(GRAPH_DIR / "module2_quality_confusion_matrix.png"))

    _write_json(REPORT_DIR / "module2_metrics.json", summary)
    return summary


def write_training_summary(summary: dict[str, Any]) -> Path:
    """Write the combined training summary JSON."""
    _ensure_dirs()
    path = REPORT_DIR / "training_summary.json"
    _write_json(path, summary)
    return path


def _ensure_dirs() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    GRAPH_DIR.mkdir(parents=True, exist_ok=True)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(_json_safe(payload), f, indent=2)


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def _target_scores(dataframe: pd.DataFrame, cfg: dict) -> pd.Series:
    scores = [get_target_score(row, cfg) for _, row in dataframe.iterrows()]
    return pd.Series(scores, index=dataframe.index, dtype=float)


def _series_summary(series: pd.Series) -> dict[str, Any]:
    numeric = pd.to_numeric(series, errors="coerce").dropna()
    if numeric.empty:
        return {"count": 0}
    return {
        "count": int(numeric.count()),
        "mean": round(float(numeric.mean()), 4),
        "std": round(float(numeric.std(ddof=0)), 4),
        "min": round(float(numeric.min()), 4),
        "median": round(float(numeric.median()), 4),
        "max": round(float(numeric.max()), 4),
    }


def _numeric_feature_frame(dataframe: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    available = [column for column in columns if column in dataframe.columns]
    output = pd.DataFrame(index=dataframe.index)
    for column in available:
        output[column] = pd.to_numeric(dataframe[column], errors="coerce")
    return output.dropna(axis=1, how="all")


def _save_fig(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()


def _hist_plot(series: pd.Series, title: str, xlabel: str, path: Path) -> None:
    plt.figure(figsize=(8, 5))
    sns.histplot(series, bins=20, kde=True, color="#2563eb")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("Rows")
    _save_fig(path)


def _bar_plot(series: pd.Series, title: str, xlabel: str, ylabel: str, path: Path) -> None:
    plt.figure(figsize=(9, 5))
    ax = sns.barplot(x=series.index.astype(str), y=series.values, color="#2563eb")
    ax.bar_label(ax.containers[0], fontsize=8)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.xticks(rotation=25, ha="right")
    _save_fig(path)


def _scatter_plot(
    dataframe: pd.DataFrame,
    x_column: str,
    y_column: str,
    title: str,
    xlabel: str,
    ylabel: str,
    path: Path,
) -> None:
    plot_df = dataframe[[x_column, y_column]].apply(pd.to_numeric, errors="coerce").dropna()
    plt.figure(figsize=(7, 5))
    sns.scatterplot(data=plot_df, x=x_column, y=y_column, color="#2563eb", alpha=0.7)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    _save_fig(path)


def _feature_hist_grid(dataframe: pd.DataFrame, columns: list[str], path: Path) -> None:
    columns = [column for column in columns if column in dataframe.columns]
    if not columns:
        return
    rows = int(np.ceil(len(columns) / 3))
    fig, axes = plt.subplots(rows, 3, figsize=(14, max(4, rows * 3.2)))
    axes_array = np.asarray(axes).reshape(-1)
    for index, column in enumerate(columns):
        sns.histplot(dataframe[column].dropna(), bins=20, ax=axes_array[index], color="#2563eb")
        axes_array[index].set_title(column)
    for index in range(len(columns), len(axes_array)):
        axes_array[index].axis("off")
    fig.suptitle("Module 1 Feature Distributions", y=1.01)
    _save_fig(path)


def _correlation_heatmap(dataframe: pd.DataFrame, path: Path) -> None:
    corr = dataframe.corr(numeric_only=True)
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="vlag", center=0, square=True)
    plt.title("Module 1 Feature Correlation")
    _save_fig(path)


def _regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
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
        "pearson_correlation": _pearson_correlation(y_true, y_pred),
        "within_0_25": round(float(np.mean(absolute_errors <= 0.25)), 4),
        "within_0_5": round(float(np.mean(absolute_errors <= 0.5)), 4),
        "within_1_0": round(float(np.mean(absolute_errors <= 1.0)), 4),
        "prediction_mean": round(float(np.mean(y_pred)), 4),
        "target_mean": round(float(np.mean(y_true)), 4),
    }


def _pearson_correlation(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) <= 1 or np.std(y_true) == 0 or np.std(y_pred) == 0:
        return 0.0
    return round(float(np.corrcoef(y_true, y_pred)[0, 1]), 4)


def _prediction_scatter(dataframe: pd.DataFrame, prediction_column: str, title: str, path: Path) -> None:
    plt.figure(figsize=(7, 6))
    sns.scatterplot(
        data=dataframe,
        x="target_score",
        y=prediction_column,
        hue="split",
        alpha=0.65,
    )
    lower = float(min(dataframe["target_score"].min(), dataframe[prediction_column].min()))
    upper = float(max(dataframe["target_score"].max(), dataframe[prediction_column].max()))
    plt.plot([lower, upper], [lower, upper], linestyle="--", color="#111827", linewidth=1)
    plt.title(title)
    plt.xlabel("Actual Target Score")
    plt.ylabel("Predicted Score")
    _save_fig(path)


def _residual_plot(dataframe: pd.DataFrame, path: Path) -> None:
    residuals = pd.DataFrame(
        {
            "split": dataframe["split"],
            "weight_residual": dataframe["target_score"] - dataframe["weight_prediction"],
            "difficulty_residual": dataframe["target_score"] - dataframe["difficulty_prediction"],
        }
    )
    melted = residuals.melt(id_vars="split", var_name="model", value_name="residual")
    plt.figure(figsize=(9, 5))
    sns.histplot(data=melted, x="residual", hue="model", bins=24, kde=True, element="step")
    plt.axvline(0, linestyle="--", color="#111827", linewidth=1)
    plt.title("Module 2 Prediction Residuals")
    plt.xlabel("Actual - Predicted")
    plt.ylabel("Rows")
    _save_fig(path)


def _feature_importance_plot(model: Any, feature_names: list[str], title: str, path: Path) -> None:
    importances = getattr(model, "feature_importances_", None)
    if importances is None:
        importances = np.zeros(len(feature_names), dtype=float)
    data = (
        pd.DataFrame({"feature": feature_names, "importance": np.asarray(importances, dtype=float)})
        .sort_values("importance", ascending=False)
    )
    plt.figure(figsize=(9, 5))
    sns.barplot(data=data, x="importance", y="feature", color="#2563eb")
    plt.title(title)
    plt.xlabel("Importance")
    plt.ylabel("")
    _save_fig(path)


def _quality_confusion_matrix(y_true: pd.Series, y_pred: pd.Series, split_name: str, path: Path) -> None:
    matrix = confusion_matrix(y_true, y_pred, labels=QUALITY_LABELS)
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=QUALITY_LABELS,
        yticklabels=QUALITY_LABELS,
    )
    plt.title(f"Quality Classifier Confusion Matrix ({split_name})")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.xticks(rotation=25, ha="right")
    plt.yticks(rotation=0)
    _save_fig(path)
