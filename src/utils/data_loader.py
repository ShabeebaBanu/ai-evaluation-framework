"""
data_loader.py
Reads the dataset from a local workbook/CSV or Google Sheets and returns
train/test/predict splits.
"""
import json
import pandas as pd
from pathlib import Path
from loguru import logger
from src.utils.config_loader import Config, get_col


def load_sheet(cfg: dict = None) -> pd.DataFrame:
    if cfg is None:
        cfg = Config.get()

    dataset_cfg = cfg["dataset"]
    source = str(dataset_cfg.get("source", "google_sheets")).lower().replace("-", "_")
    local_path = dataset_cfg.get("local_path")
    if source in {"local", "file"} or local_path:
        if not local_path:
            raise ValueError("dataset.local_path is required when dataset.source is 'local'.")
        dataset_path = Path(local_path)
        if not dataset_path.is_absolute():
            dataset_path = Path(__file__).resolve().parents[2] / dataset_path
        if not dataset_path.exists():
            raise FileNotFoundError(f"Local dataset file not found: {dataset_path}")

        worksheet_name = dataset_cfg.get("worksheet_name")
        logger.info(f"Loading local dataset from {dataset_path}")
        if dataset_path.suffix.lower() in {".xlsx", ".xls"}:
            sheet_name = worksheet_name or 0
            df = pd.read_excel(dataset_path, sheet_name=sheet_name)
        elif dataset_path.suffix.lower() == ".csv":
            df = pd.read_csv(dataset_path)
        else:
            raise ValueError("Local dataset must be an .xlsx, .xls, or .csv file.")
        logger.info(f"Loaded {len(df)} records.")
        return df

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
    if col not in df.columns:
        return pd.DataFrame(columns=df.columns)
    return df[df[col] == purpose].reset_index(drop=True)


def load_splits(cfg: dict = None):
    """Load and return (train_df, test_df, predict_df)."""
    if cfg is None:
        cfg = Config.get()
    df = load_sheet(cfg)

    purpose_col = get_col(cfg, "purpose")
    if purpose_col in df.columns:
        train = get_split(df, "train", cfg)
        test = get_split(df, "test", cfg)
        predict = get_split(df, "predict", cfg)
    else:
        train, test = split_train_test(df, cfg)
        predict = pd.DataFrame(columns=df.columns)
        logger.info(
            f"No '{purpose_col}' column found; created deterministic "
            f"train/test split using training.test_size={cfg['training'].get('test_size', 0.2)}."
        )

    logger.info(f"Split sizes — train: {len(train)}, test: {len(test)}, predict: {len(predict)}")
    return train, test, predict


def split_train_test(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create a deterministic train/test split when no purpose column exists."""
    from sklearn.model_selection import train_test_split

    test_size = float(cfg.get("training", {}).get("test_size", 0.2))
    random_state = int(cfg.get("training", {}).get("random_state", 42))
    cols = cfg["dataset"]["columns"]
    stratify = None
    quality_col = cols.get("answer_quality")
    if quality_col in df.columns and df[quality_col].notna().all():
        counts = df[quality_col].value_counts()
        if not counts.empty and counts.min() >= 2:
            stratify = df[quality_col]

    train, test = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        shuffle=True,
        stratify=stratify,
    )
    return train.reset_index(drop=True), test.reset_index(drop=True)
