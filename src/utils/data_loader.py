"""
data_loader.py
Reads the dataset from Google Sheets and returns train/test/predict splits.
"""
import json
import pandas as pd
from pathlib import Path
from loguru import logger
from src.utils.config_loader import Config, get_col


def load_sheet(cfg: dict = None) -> pd.DataFrame:
    if cfg is None:
        cfg = Config.get()

    sheet_url = cfg["dataset"]["google_sheet_url"]
    worksheet_name = cfg["dataset"]["worksheet_name"]

    # Extract the sheet ID from the URL
    # Works with both /edit and /export URLs
    import re
    match = re.search(r"/spreadsheets/d/([a-zA-Z0-9_-]+)", sheet_url)
    if not match:
        raise ValueError(f"Could not extract Sheet ID from URL: {sheet_url}")
    
    sheet_id = match.group(1)

    # Build the CSV export URL with the worksheet (tab) name
    csv_url = (
        f"https://docs.google.com/spreadsheets/d/{sheet_id}"
        f"/gviz/tq?tqx=out:csv&sheet={worksheet_name}"
    )

    logger.info(f"Loading sheet '{worksheet_name}' from Google Sheets (public CSV)...")
    df = pd.read_csv(csv_url)
    logger.info(f"Loaded {len(df)} records.")
    return df


def get_target_score(row: pd.Series, cfg: dict) -> float:
    """
    Return human_score if available, else fall back to ai_score.
    Priority rule: human_score > ai_score.
    """
    hs_col = get_col(cfg, "human_score")
    ai_col = get_col(cfg, "ai_score")
    hs = row.get(hs_col)
    ai = row.get(ai_col)
    if pd.notna(hs) and hs != "":
        return float(hs)
    return float(ai) if pd.notna(ai) else 0.0


def parse_evaluation_criteria(raw: str) -> dict:
    """Parse evaluation_criteria JSON string into a dict."""
    defaults = {
        "concept_marks_weight": 2,
        "reasoning_marks_weight": 1,
        "explanation_depth_weight": 0.5,
        "organization_weight": 0.5,
        "relevance_weight": 0.5,
        "completeness_weight": 0.5,
        "contradiction_penalty": -1,
        "total_marks": 5,
    }
    if not raw or pd.isna(raw):
        return defaults
    try:
        parsed = json.loads(str(raw))
        defaults.update(parsed)
        return defaults
    except (json.JSONDecodeError, TypeError):
        logger.warning("Could not parse evaluation_criteria; using defaults.")
        return defaults


def get_split(df: pd.DataFrame, purpose: str, cfg: dict) -> pd.DataFrame:
    """Return rows matching the given purpose (train/test/predict)."""
    col = get_col(cfg, "purpose")
    return df[df[col] == purpose].reset_index(drop=True)


def load_splits(cfg: dict = None):
    """Load and return (train_df, test_df, predict_df)."""
    if cfg is None:
        cfg = Config.get()
    df = load_sheet(cfg)
    train = get_split(df, "train", cfg)
    test = get_split(df, "test", cfg)
    predict = get_split(df, "predict", cfg)
    logger.info(f"Split sizes — train: {len(train)}, test: {len(test)}, predict: {len(predict)}")
    return train, test, predict
