"""Module 1 adapter for the team evaluation framework.

This file keeps the original team-facing Module 1 contract while delegating the
actual analysis to the richer Cleanstream Module 1 feature pipeline.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from loguru import logger

from src.module1.module1_features import build_module1_features
from src.module1.preprocessing.preprocessing import clean_text, tokenize_text


DEFAULT_MODULE1_SETTINGS = {
    "similarity_backend": "sentence-bert",
    "concept_source": "auto",
    "training_concept_source": "auto",
    "concept_backend": "nli",
    "reasoning_backend": "nli",
    "contradiction_backend": "nli",
    "language_check_backend": "simple",
    "apply_language_penalty": False,
    "require_model_answer": False,
    "max_concepts": 20,
    "cross_question_margin": 0.05,
    "concept_reference_path": Path("data") / "reference" / "concepts.csv",
    "generated_concepts_path": Path("data") / "reference" / "generated_concepts.csv",
    "question_requirements_path": Path("data") / "reference" / "question_requirements.csv",
    "concept_model_path": Path("models") / "module1" / "concept_coverage_model",
    "concept_generator_backend": "flan-t5",
    "concept_generator_model_name": "google/flan-t5-small",
}


def analyze(
    question: str,
    student_answer: str,
    scheme: str,
    evaluation_criteria: str = "",
    difficulty_level: str = "MEDIUM",
    keywords: Any = None,
    training_mode: bool = False,
    question_id: str = "Q_SINGLE",
    cfg: dict | None = None,
) -> dict:
    """Run Cleanstream Module 1 for a single answer and return the team contract."""
    row = {
        "id": "single",
        "question_id": question_id or "Q_SINGLE",
        "question": question,
        "synthetic_answer": student_answer,
        "scheme": scheme,
        "evaluation_criteria": evaluation_criteria,
        "difficulty_level": difficulty_level,
        "keywords": keywords or "",
    }
    records = analyze_records(pd.DataFrame([row]), cfg=cfg, training_mode=training_mode)
    return records[0]


def analyze_records(
    dataframe: pd.DataFrame,
    cfg: dict | None = None,
    training_mode: bool = False,
) -> list[dict]:
    """Run Cleanstream Module 1 over a dataframe and return Module 2-ready dicts."""
    features = analyze_dataframe(dataframe, cfg=cfg, training_mode=training_mode)
    return [to_team_contract(row) for _, row in features.iterrows()]


def analyze_dataframe(
    dataframe: pd.DataFrame,
    cfg: dict | None = None,
    training_mode: bool = False,
) -> pd.DataFrame:
    """Run the Cleanstream Module 1 feature dataframe pipeline."""
    settings = get_module1_settings(cfg)
    columns = get_dataset_columns(cfg)
    prepared = prepare_input_dataframe(dataframe, columns)

    concept_source = (
        settings["training_concept_source"]
        if training_mode
        else settings["concept_source"]
    )

    logger.debug(
        "Module 1: Cleanstream pipeline "
        f"concept_source={concept_source}, concept_backend={settings['concept_backend']}, "
        f"similarity={settings['similarity_backend']}"
    )

    return build_module1_features(
        prepared,
        model_answer_column="scheme",
        student_answer_column="synthetic_answer",
        question_id_column="question_id",
        max_concepts=int(settings["max_concepts"]),
        require_model_answer=bool(settings["require_model_answer"]),
        similarity_backend=str(settings["similarity_backend"]),
        cross_question_margin=float(settings["cross_question_margin"]),
        reasoning_backend=str(settings["reasoning_backend"]),
        nli_model_name=str(settings["nli_model"]),
        contradiction_backend=str(settings["contradiction_backend"]),
        question_requirements_path=settings["question_requirements_path"],
        language_check_backend=str(settings["language_check_backend"]),
        apply_language_penalty=bool(settings["apply_language_penalty"]),
        concept_reference_path=settings["concept_reference_path"],
        concept_source=str(concept_source),
        generated_concepts_path=settings["generated_concepts_path"],
        concept_generator_backend=str(settings["concept_generator_backend"]),
        concept_generator_model_name=str(settings["concept_generator_model_name"]),
        concept_backend=str(settings["concept_backend"]),
        concept_model_path=settings["concept_model_path"],
        concept_nli_model_name=str(settings["concept_nli_model"]),
        target_score_column=str(columns.get("ai_score", "ai_score")),
    )


def prepare_input_dataframe(dataframe: pd.DataFrame, columns: dict[str, str]) -> pd.DataFrame:
    """Normalize the configured team dataset columns into Cleanstream names."""
    prepared = dataframe.copy()
    rename_map = {
        columns.get("question_id", "question_id"): "question_id",
        columns.get("question", "question"): "question",
        columns.get("synthetic_answer", "synthetic_answer"): "synthetic_answer",
        columns.get("scheme", "scheme"): "scheme",
        columns.get("difficulty_level", "difficulty_level"): "difficulty_level",
        columns.get("keywords", "keywords"): "keywords",
        columns.get("evaluation_criteria", "evaluation_criteria"): "evaluation_criteria",
        columns.get("ai_score", "ai_score"): "ai_score",
        columns.get("human_score", "human_score"): "human_score",
        columns.get("answer_quality", "answer_quality"): "answer_quality",
        columns.get("id", "id"): "id",
    }
    prepared = prepared.rename(
        columns={
            source: target
            for source, target in rename_map.items()
            if source in prepared.columns and source != target
        }
    )

    if "question_id" not in prepared.columns:
        prepared["question_id"] = [f"Q_ROW_{index + 1}" for index in range(len(prepared))]
    if "question" not in prepared.columns:
        prepared["question"] = ""
    if "synthetic_answer" not in prepared.columns:
        prepared["synthetic_answer"] = ""
    if "scheme" not in prepared.columns:
        prepared["scheme"] = ""
    if "keywords" not in prepared.columns:
        prepared["keywords"] = ""
    if "difficulty_level" not in prepared.columns:
        prepared["difficulty_level"] = "MEDIUM"
    if "ai_score" not in prepared.columns:
        prepared["ai_score"] = None
    return prepared


def get_module1_settings(cfg: dict | None) -> dict[str, Any]:
    """Read Module 1 settings from config while keeping Cleanstream defaults."""
    module_cfg = ((cfg or {}).get("models", {}) or {}).get("module1", {}) or {}
    settings = dict(DEFAULT_MODULE1_SETTINGS)
    settings.update(
        {
            key: module_cfg[key]
            for key in settings
            if key in module_cfg
        }
    )
    settings["nli_model"] = module_cfg.get(
        "nli_model",
        "MoritzLaurer/deberta-v3-base-mnli-fever-anli",
    )
    settings["concept_nli_model"] = module_cfg.get(
        "concept_nli_model",
        settings["nli_model"],
    )
    if "concept_generator_model" in module_cfg:
        settings["concept_generator_model_name"] = module_cfg["concept_generator_model"]
    return settings


def get_dataset_columns(cfg: dict | None) -> dict[str, str]:
    return (((cfg or {}).get("dataset", {}) or {}).get("columns", {}) or {})


def to_team_contract(row: pd.Series) -> dict:
    """Map Cleanstream feature columns to the Module 2/3 input contract."""
    raw = {key: make_json_safe(value) for key, value in row.to_dict().items()}
    word_count = int_number(
        row.get("answer_word_count", row.get("student_answer_length", 0)),
        default=len(tokenize_text(row.get("student_answer", ""))),
    )
    spelling_errors = int_number(row.get("spelling_error_count", 0))
    grammar_errors = int_number(row.get("grammar_error_count", 0))
    reasoning_score = float_number(row.get("reasoning_quality_score", 0.0))

    record = {
        **raw,
        "semantic_similarity_score": float_number(row.get("semantic_similarity_score", 0.0)),
        "concept_coverage_ratio": float_number(
            row.get("concept_coverage_ratio", row.get("concepts_covered_ratio", 0.0))
        ),
        "concepts_present": list_value(row, "concepts_present_list", "concepts_present"),
        "concepts_partial": list_value(row, "concepts_partial_list", "concepts_partial"),
        "concepts_missing": list_value(row, "concepts_missing_list", "concepts_missing"),
        "reasoning_score": reasoning_score,
        "reasoning_quality": normalize_quality_label(row.get("reasoning_quality", "POOR")),
        "contradiction_score": float_number(row.get("contradiction_score", 0.0)),
        "contradiction_status": contradiction_status(row),
        "contradiction_details": contradiction_details(row),
        "grammar_score": score_from_errors(grammar_errors, word_count),
        "spelling_score": score_from_errors(spelling_errors, word_count),
        "language_quality_score": float_number(row.get("language_quality_score", 1.0), 1.0),
        "difficulty_level": normalize_difficulty(row.get("difficulty_level", row.get("difficulty", "MEDIUM"))),
        "token_count": word_count,
    }
    return record


def list_value(row: pd.Series, list_column: str, text_column: str) -> list[str]:
    value = row.get(list_column)
    if isinstance(value, list):
        return [str(item) for item in value if clean_text(item)]
    text = row.get(text_column)
    if isinstance(text, list):
        return [str(item) for item in text if clean_text(item)]
    if text is None or is_missing(text):
        return []
    return [part.strip() for part in str(text).split("; ") if clean_text(part)]


def contradiction_status(row: pd.Series) -> str:
    score = float_number(row.get("contradiction_score", 0.0))
    detected = bool_value(row.get("contradiction_detected", False))
    if detected and score >= 0.75:
        return "MAJOR"
    if detected:
        return "MINOR"
    return "NONE"


def contradiction_details(row: pd.Series) -> list[dict[str, Any]]:
    detail = str(row.get("contradiction_detail", "") or "").strip()
    source = str(row.get("contradiction_source_concept", "") or "").strip()
    if not detail and not source:
        return []
    return [
        {
            "detail": detail,
            "source_concept": source,
            "score": float_number(row.get("contradiction_score", 0.0)),
            "backend": str(row.get("contradiction_backend", "")),
        }
    ]


def score_from_errors(error_count: int, word_count: int) -> float:
    return round(max(0.0, 1.0 - (error_count / max(word_count, 1))), 4)


def normalize_quality_label(value: Any) -> str:
    text = str(value or "POOR").strip()
    return text.upper() if text else "POOR"


def normalize_difficulty(value: Any) -> str:
    text = str(value or "MEDIUM").strip().upper()
    return text or "MEDIUM"


def float_number(value: Any, default: float = 0.0) -> float:
    if value is None or is_missing(value):
        return default
    try:
        return round(float(value), 4)
    except (TypeError, ValueError):
        return default


def int_number(value: Any, default: int = 0) -> int:
    if value is None or is_missing(value):
        return default
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def bool_value(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    return text in {"1", "true", "yes", "y"}


def make_json_safe(value: Any) -> Any:
    if isinstance(value, list):
        return [make_json_safe(item) for item in value]
    if isinstance(value, dict):
        return {str(key): make_json_safe(item) for key, item in value.items()}
    if value is None or is_missing(value):
        return None
    if hasattr(value, "item"):
        try:
            return value.item()
        except ValueError:
            return value
    return value


def is_missing(value: Any) -> bool:
    try:
        result = pd.isna(value)
    except (TypeError, ValueError):
        return False
    if isinstance(result, bool):
        return result
    return False
