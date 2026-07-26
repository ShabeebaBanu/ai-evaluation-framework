"""
predict_module1.py
Module 1 Prediction — Run NLU analysis on a single input.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.module1.analyzer import analyze
from src.utils.config_loader import Config


def run(
    question: str,
    student_answer: str,
    scheme: str,
    evaluation_criteria: str = "",
    difficulty_level: str = "MEDIUM",
    question_id: str = "Q_SINGLE",
    cfg: dict = None,
) -> dict:
    if cfg is None:
        cfg = Config.get()

    return analyze(
        question=question,
        student_answer=student_answer,
        scheme=scheme,
        evaluation_criteria=evaluation_criteria,
        difficulty_level=difficulty_level,
        keywords=None,
        training_mode=False,
        question_id=question_id,
        cfg=cfg,
    )


if __name__ == "__main__":
    # Quick smoke test
    sample = {
        "question": "Explain the process of photosynthesis and its importance to life on Earth.",
        "student_answer": (
            "Photosynthesis is the process by which plants convert sunlight into food. "
            "It uses carbon dioxide and water, and produces glucose and oxygen as a result. "
            "Because of this, photosynthesis is the foundation of most food chains on Earth "
            "and is responsible for the oxygen in our atmosphere."
        ),
        "scheme": (
            "Photosynthesis: light-dependent reactions in thylakoids produce ATP and NADPH; "
            "Calvin cycle in stroma fixes CO2 into glucose. Chlorophyll absorbs light. "
            "Produces O2 as byproduct. Importance: primary energy source for ecosystems, "
            "oxygen production, carbon cycle regulation."
        ),
        "evaluation_criteria": '{"total_marks": 10}',
        "difficulty_level": "MEDIUM",
    }
    result = run(**sample)
    import json
    print(json.dumps(result, indent=2, default=str))
