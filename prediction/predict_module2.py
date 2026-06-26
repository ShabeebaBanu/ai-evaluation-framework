"""
predict_module2.py
Module 2 Prediction — Score a single answer given Module 1 output.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.module2.scorer import score
from src.utils.config_loader import Config


def run(
    module1_output: dict,
    evaluation_criteria_raw,
    cfg: dict = None,
) -> dict:
    if cfg is None:
        cfg = Config.get()
    return score(module1_output, evaluation_criteria_raw, cfg)


if __name__ == "__main__":
    import json
    sample_m1 = {
        "semantic_similarity_score": 0.78,
        "concept_coverage_ratio": 0.67,
        "reasoning_score": 0.55,
        "contradiction_score": 0.10,
        "grammar_score": 0.90,
        "spelling_score": 0.95,
        "contradiction_status": "NONE",
        "difficulty_level": "MEDIUM",
        "token_count": 85,
    }
    result = run(sample_m1, '{"total_marks": 10}')
    print(json.dumps(result, indent=2, default=str))
