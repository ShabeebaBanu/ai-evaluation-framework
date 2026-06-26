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
from pathlib import Path
from loguru import logger

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.config_loader import Config


def main():
    cfg = Config.get()
    start = time.time()

    logger.info("╔══════════════════════════════════════════════════════╗")
    logger.info("║   HUMAN-ALIGNED AI EVALUATION — TRAINING PIPELINE   ║")
    logger.info("╚══════════════════════════════════════════════════════╝")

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

    elapsed = time.time() - start
    logger.success(f"\n✅ Full training pipeline complete in {elapsed:.1f}s")
    logger.info("Models saved to models/module1/, models/module2/, models/module3/")
    logger.info("Run the prediction pipeline: python prediction/predict_pipeline.py")


if __name__ == "__main__":
    main()
