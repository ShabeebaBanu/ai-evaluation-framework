"""
test_integration.py
Integration test: runs the full 3-module prediction pipeline end-to-end
using mock/in-memory inputs (no Google Sheets required).
"""
import pytest
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from prediction.predict_pipeline import evaluate_single
from src.utils.config_loader import Config

SAMPLE_INPUT = {
    "question": "Explain the causes of the First World War.",
    "student_answer": (
        "The First World War was caused by a complex web of factors. "
        "The assassination of Archduke Franz Ferdinand triggered the war, "
        "because it activated the alliance system. Therefore, Germany, "
        "Austria-Hungary, Russia, France, and Britain were quickly drawn in. "
        "Militarism and nationalism had been growing for decades, which led to "
        "an arms race across Europe. The alliance system meant that a local "
        "conflict consequently became a global war."
    ),
    "scheme": (
        "Causes: assassination of Archduke Franz Ferdinand (immediate cause), "
        "alliance system (Triple Entente and Triple Alliance), militarism, "
        "nationalism, imperialism, arms race, Balkan tensions. "
        "Long-term vs short-term causes. Role of major powers."
    ),
    "evaluation_criteria_raw": (
        '{"concept_marks_weight":2,"reasoning_marks_weight":1,"explanation_depth_weight":0.5,'
        '"organization_weight":0.5,"relevance_weight":0.5,"completeness_weight":0.5,'
        '"contradiction_penalty":-1,"total_marks":5}'
    ),
    "difficulty_level": "HIGH",
    "question_id": "INTEGRATION_TEST_001",
}


@pytest.mark.integration
class TestFullPipeline:
    """
    These tests require trained models in models/module2/.
    Skip with: pytest -m "not integration" for unit-only runs.
    """

    def test_pipeline_returns_report(self):
        cfg = Config.get()
        report = evaluate_single(**SAMPLE_INPUT, cfg=cfg)
        assert isinstance(report, dict)

    def test_report_has_required_keys(self):
        cfg = Config.get()
        report = evaluate_single(**SAMPLE_INPUT, cfg=cfg)
        required = [
            "final_score", "scaled_score", "total_marks",
            "predicted_quality", "feedback",
            "missing_concepts", "consistency_status", "fairness_status",
        ]
        for key in required:
            assert key in report, f"Missing key in report: {key}"

    def test_score_within_valid_range(self):
        cfg = Config.get()
        report = evaluate_single(**SAMPLE_INPUT, cfg=cfg)
        assert 0 <= report["scaled_score"] <= report["total_marks"]

    def test_quality_label_valid(self):
        cfg = Config.get()
        report = evaluate_single(**SAMPLE_INPUT, cfg=cfg)
        valid_labels = {"NO_RESPONSE", "VERY_LIMITED", "BASIC", "GOOD", "EXCELLENT"}
        assert report["predicted_quality"] in valid_labels

    def test_fairness_status_valid(self):
        cfg = Config.get()
        report = evaluate_single(**SAMPLE_INPUT, cfg=cfg)
        assert report["fairness_status"] in ("PASS", "WARNING", "FAIL")

    def test_consistency_status_valid(self):
        cfg = Config.get()
        report = evaluate_single(**SAMPLE_INPUT, cfg=cfg)
        assert report["consistency_status"] in ("PASS", "WARNING", "FAIL")

    def test_score_display_format(self):
        cfg = Config.get()
        report = evaluate_single(**SAMPLE_INPUT, cfg=cfg)
        assert "/" in report["final_score"]
