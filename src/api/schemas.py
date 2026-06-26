"""
schemas.py
Pydantic request/response schemas for the FastAPI application.
"""
from pydantic import BaseModel, Field
from typing import Optional, Any


# ── Request Models ──────────────────────────────────────────────

class EvaluateRequest(BaseModel):
    question: str = Field(..., description="The exam question")
    student_answer: str = Field(..., description="The student's descriptive answer")
    scheme: str = Field(..., description="The model/marking scheme answer")
    evaluation_criteria: Optional[str] = Field(
        default='{"total_marks": 10}',
        description="JSON string of evaluation criteria weights",
    )
    difficulty_level: Optional[str] = Field(default="MEDIUM", description="LOW | MEDIUM | HIGH")
    question_id: Optional[str] = Field(default="", description="Optional question identifier")


class TrainRequest(BaseModel):
    confirm: bool = Field(default=False, description="Set to true to confirm re-training")


# ── Response Models ─────────────────────────────────────────────

class EvaluationReport(BaseModel):
    question_id: str
    question: str
    student_answer_preview: str
    difficulty_level: str
    final_score: str
    scaled_score: float
    total_marks: float
    normalized_score: float
    predicted_quality: str
    quality_confidence: float
    feedback: str
    missing_concepts: list[str]
    consistency_status: str
    consistency_note: str
    fairness_status: str
    fairness_report: list[dict]
    explainability_summary: dict
    module1: dict
    module2: dict


class HealthResponse(BaseModel):
    status: str
    message: str


class ModelStatusResponse(BaseModel):
    module1_models: list[str]
    module2_models: list[str]
    module3_models: list[str]
    all_ready: bool


class TrainResponse(BaseModel):
    success: bool
    message: str
