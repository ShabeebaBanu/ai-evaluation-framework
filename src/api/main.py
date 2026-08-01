"""
main.py
FastAPI Application — Human-Aligned AI Evaluation Framework API.

Endpoints:
  POST /evaluate       — Evaluate a student answer
  POST /train          — Trigger re-training pipeline
  GET  /health         — Health check
  GET  /model-status   — Check which models are loaded
"""
import sys
import subprocess
from pathlib import Path
from loguru import logger
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.api.schemas import (
    EvaluateRequest, EvaluationReport,
    TrainRequest, TrainResponse,
    HealthResponse, ModelStatusResponse,
)
from src.utils.config_loader import Config
from src.utils.model_utils import list_models

app = FastAPI(
    title="Human-Aligned AI Evaluation API",
    description="AI-powered subjective answer evaluation framework",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Endpoints ───────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse)
def health_check():
    return HealthResponse(status="ok", message="API is running.")


@app.get("/model-status", response_model=ModelStatusResponse)
def model_status():
    cfg = Config.get()
    m1_models = list_models(cfg["models"]["module1"]["save_dir"])
    m2_models = list_models(cfg["models"]["module2"]["save_dir"])
    m3_models = list_models(cfg["models"]["module3"]["save_dir"])
    required_m1 = {"module1_score_calibrator", "module1_quality_classifier"}
    required_m2 = {"weight_learning_model", "difficulty_scoring_model", "quality_classifier"}
    required_m3 = {"module3_score_consistency_model", "module3_feedback_category_classifier"}
    all_ready = (
        required_m1.issubset(set(m1_models))
        and required_m2.issubset(set(m2_models))
        and required_m3.issubset(set(m3_models))
    )
    return ModelStatusResponse(
        module1_models=m1_models,
        module2_models=m2_models,
        module3_models=m3_models,
        all_ready=all_ready,
    )


@app.post("/evaluate", response_model=EvaluationReport)
def evaluate(request: EvaluateRequest):
    """
    Evaluate a student's descriptive answer.
    Runs the complete 3-module pipeline and returns a full evaluation report.
    """
    from prediction.predict_pipeline import evaluate_single
    cfg = Config.get()

    try:
        report = evaluate_single(
            question=request.question,
            student_answer=request.student_answer,
            scheme=request.scheme,
            evaluation_criteria_raw=request.evaluation_criteria,
            difficulty_level=request.difficulty_level.upper(),
            question_id=request.question_id,
            cfg=cfg,
        )
        return EvaluationReport(**report)
    except FileNotFoundError as e:
        raise HTTPException(
            status_code=503,
            detail=f"Models not trained yet. Please run the training pipeline first. ({e})"
        )
    except Exception as e:
        logger.exception("Evaluation failed")
        raise HTTPException(status_code=500, detail=str(e))


def _run_training():
    """Background task to run the full training pipeline."""
    logger.info("Starting background training pipeline...")
    result = subprocess.run(
        [sys.executable, "training/train_all.py"],
        capture_output=True, text=True
    )
    if result.returncode == 0:
        logger.success("Background training completed successfully.")
    else:
        logger.error(f"Training failed:\n{result.stderr}")


@app.post("/train", response_model=TrainResponse)
def trigger_training(request: TrainRequest, background_tasks: BackgroundTasks):
    """
    Trigger re-training of all models. Requires confirm=true.
    Training runs in the background; check logs for progress.
    """
    if not request.confirm:
        return TrainResponse(success=False, message="Set confirm=true to start training.")
    background_tasks.add_task(_run_training)
    return TrainResponse(success=True, message="Training pipeline started in background. Check logs for progress.")


# ── Entry point ─────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    cfg = Config.get()
    uvicorn.run(
        "src.api.main:app",
        host=cfg["api"]["host"],
        port=cfg["api"]["port"],
        reload=cfg["api"]["reload"],
    )
