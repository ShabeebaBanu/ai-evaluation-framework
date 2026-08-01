"""
train_all.py
Full Training Pipeline Orchestrator.

Executes:
  1. Module 1 — Feature extraction from training data
  2. Module 2 — Train all scoring models
  3. Module 3 — Seed history, preload feedback model

Usage:
    python training/train_all.py
"""
import sys
import time
import json
from pathlib import Path
from loguru import logger

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.config_loader import Config
from training.reporting import REPORT_DIR, write_training_summary
from training.supervised_artifacts import generate_system_evaluation_report


def main():
    cfg = Config.get()
    start = time.time()
    cuda = _cuda_summary()

    logger.info("╔══════════════════════════════════════════════════════╗")
    logger.info("║   HUMAN-ALIGNED AI EVALUATION — TRAINING PIPELINE   ║")
    logger.info("╚══════════════════════════════════════════════════════╝")
    logger.info(
        f"Compute device: {cuda['device']} "
        f"({cuda.get('device_name') or 'no CUDA device detected'})"
    )

    # --- Step 1: Module 1 ---
    logger.info("\n[STEP 1/3] Module 1: NLU Feature Extraction")
    from training.train_module1 import run as run_m1
    run_m1(cfg)

    # --- Step 2: Module 2 ---
    logger.info("\n[STEP 2/3] Module 2: Scoring Model Training")
    from training.train_module2 import run as run_m2
    run_m2(cfg)

    # --- Step 3: Module 3 ---
    logger.info("\n[STEP 3/3] Module 3: Feedback Model & History Seeding")
    from training.train_module3 import run as run_m3
    run_m3(cfg)

    # --- Step 4: System Evaluation ---
    logger.info("\n[STEP 4/4] System Evaluation Metrics + Batch Reports")
    system_evaluation = generate_system_evaluation_report(cfg)

    elapsed = time.time() - start
    summary_path = write_training_summary(
        {
            "elapsed_seconds": round(elapsed, 2),
            "cuda": cuda,
            "dataset": _load_report_json("dataset_summary.json"),
            "module1": _load_report_json("module1_feature_summary.json"),
            "module1_models": _load_report_json("module1_model_metrics.json"),
            "module2": _load_report_json("module2_metrics.json"),
            "module3_models": _load_report_json("module3_model_metrics.json"),
            "module3": {
                "history_file": "models/module3/answer_history.json",
            },
            "system_evaluation": system_evaluation,
        }
    )
    logger.success(f"\n✅ Full training pipeline complete in {elapsed:.1f}s")
    logger.info("Models saved to models/module1/, models/module2/, models/module3/")
    logger.info(f"Training report saved to {summary_path}")
    logger.info("Run the prediction pipeline: python prediction/predict_pipeline.py")


def _cuda_summary() -> dict:
    try:
        import torch
    except ImportError:
        return {"available": False, "device": "cpu", "torch_version": None}

    available = bool(torch.cuda.is_available())
    return {
        "available": available,
        "device": "cuda" if available else "cpu",
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "device_count": int(torch.cuda.device_count()) if available else 0,
        "device_name": torch.cuda.get_device_name(0) if available else None,
    }


def _load_report_json(filename: str) -> dict:
    path = REPORT_DIR / filename
    if not path.exists():
        return {}
    with open(path) as f:
        return json.load(f)


if __name__ == "__main__":
    main()
