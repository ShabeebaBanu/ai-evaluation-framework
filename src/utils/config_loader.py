"""
config_loader.py
Loads and exposes the project configuration from config/config.yaml.
"""
import yaml
from pathlib import Path
from typing import Any

_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "config.yaml"


def load_config(path: Path = _CONFIG_PATH) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


class Config:
    """Singleton-style config accessor."""
    _instance: dict = None

    @classmethod
    def get(cls) -> dict:
        if cls._instance is None:
            cls._instance = load_config()
        return cls._instance

    @classmethod
    def reload(cls) -> dict:
        cls._instance = load_config()
        return cls._instance


def get_col(cfg: dict, col_name: str) -> str:
    """Return the configured column name for a dataset field."""
    return cfg["dataset"]["columns"][col_name]
