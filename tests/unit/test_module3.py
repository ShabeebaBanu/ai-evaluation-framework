"""
test_module3.py
Unit tests for Module 3: Fairness Verifier.
"""
import pytest
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.module3.fairness_verifier import verify_fairness


GOOD_M1 = {
    "contradiction_status": "NONE",
    "semantic_similarity_score": 0.75,
}

GOOD_M2 = {
    "scaled_score": 7.5,
    "total_marks": 10,
    "penalty_marks": 0.0,
    "predicted_quality": "GOOD",
    "normalized_score": 3.75,
}


class TestFairnessVerifier:
    def test_pass_on_valid_inputs(self):
        result = verify_fairness(GOOD_M1, GOOD_M2)
        assert result["fairness_status"] == "PASS"

    def test_fail_on_out_of_range_score(self):
        m2 = {**GOOD_M2, "scaled_score": 15.0}  # exceeds total_marks
        result = verify_fairness(GOOD_M1, m2)
        assert result["fairness_status"] in ("WARNING", "FAIL")

    def test_penalty_without_contradiction_triggers_warning(self):
        m1 = {**GOOD_M1, "contradiction_status": "NONE"}
        m2 = {**GOOD_M2, "penalty_marks": -1.0}
        result = verify_fairness(m1, m2)
        # Should flag rule: penalty_only_if_contradiction
        failing_rules = [r for r in result["fairness_report"] if not r["passed"]]
        rule_names = [r["rule"] for r in failing_rules]
        assert "penalty_only_if_contradiction" in rule_names

    def test_excellent_quality_low_score_triggers_flag(self):
        m2 = {**GOOD_M2, "predicted_quality": "EXCELLENT", "normalized_score": 1.0}
        result = verify_fairness(GOOD_M1, m2)
        failing = [r["rule"] for r in result["fairness_report"] if not r["passed"]]
        assert "quality_score_alignment" in failing

    def test_report_contains_all_rules(self):
        result = verify_fairness(GOOD_M1, GOOD_M2)
        assert len(result["fairness_report"]) == 4  # number of defined rules

    def test_fairness_status_values(self):
        result = verify_fairness(GOOD_M1, GOOD_M2)
        assert result["fairness_status"] in ("PASS", "WARNING", "FAIL")
