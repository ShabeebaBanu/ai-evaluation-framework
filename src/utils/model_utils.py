"""
model_utils.py
Save, load, and version ML models.
"""
import os
import joblib
import json
from pathlib import Path
from datetime import datetime
from loguru import logger


def save_model(model, save_dir: str, model_name: str) -> Path:
    """Save a model with a timestamped version file."""
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    model_file = save_path / f"{model_name}.joblib"
    joblib.dump(model, model_file)

    # Write version manifest
    manifest = {
        "model_name": model_name,
        "saved_at": datetime.utcnow().isoformat(),
        "file": str(model_file),
    }
    manifest_file = save_path / f"{model_name}_manifest.json"
    with open(manifest_file, "w") as f:
        json.dump(manifest, f, indent=2)

    logger.info(f"Saved model '{model_name}' to {model_file}")
    return model_file


def load_model(save_dir: str, model_name: str):
    """Load a previously saved model."""
    model_file = Path(save_dir) / f"{model_name}.joblib"
    if not model_file.exists():
        raise FileNotFoundError(f"Model file not found: {model_file}")
    model = joblib.load(model_file)
    logger.info(f"Loaded model '{model_name}' from {model_file}")
    return model


def model_exists(save_dir: str, model_name: str) -> bool:
    return (Path(save_dir) / f"{model_name}.joblib").exists()


def get_model_manifest(save_dir: str, model_name: str) -> dict:
    manifest_file = Path(save_dir) / f"{model_name}_manifest.json"
    if manifest_file.exists():
        with open(manifest_file) as f:
            return json.load(f)
    return {}


def list_models(save_dir: str) -> list:
    """List all models saved in a directory."""
    p = Path(save_dir)
    if not p.exists():
        return []
    return [f.stem for f in p.glob("*.joblib")]


def resolve_huggingface_snapshot(model_name: str) -> Path | None:
    """Return a cached Hugging Face snapshot path when one is available."""
    cache_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    candidates = [
        cache_home / "hub",
        Path(os.environ.get("HUGGINGFACE_HUB_CACHE", "")),
    ]
    model_names = [model_name]
    if "/" not in model_name:
        model_names.append(f"sentence-transformers/{model_name}")

    for resolved_model_name in model_names:
        model_cache_name = "models--" + resolved_model_name.replace("/", "--")
        for cache_root in candidates:
            if not str(cache_root):
                continue
            snapshots_dir = cache_root / model_cache_name / "snapshots"
            if not snapshots_dir.exists():
                continue
            snapshots = [
                path
                for path in snapshots_dir.iterdir()
                if path.is_dir() and (path / "config.json").exists()
            ]
            if snapshots:
                return max(snapshots, key=lambda path: path.stat().st_mtime)
    return None
