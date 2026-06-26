"""
test_module2.py
Unit tests for Module 2: Partial Credit Allocation Engine and helpers.
"""
import pytest
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.module2.partial_credit import allocate_partial_credit
from src.utils.data_loader import parse_evaluation_criteria


SAMPLE_M1 = {
    "semantic_similarity_score": 0.75,
    "concept_coverage_ratio": 0.60,
    "reasoning_score": 0.50,
    "contradiction_score": 0.05,
    "grammar_score": 0.88,
    "spelling_score": 0.92,
    "contradiction_status": "NONE",
    "difficulty_level": "MEDIUM",
    "token_count": 70,
}

SAMPLE_WEIGHT = {"weight_predicted_score": 3.0, "learned_feature_weights": {}}
SAMPLE_DIFF = {"difficulty_adjusted_score": 3.1}
SAMPLE_QUALITY = {"predicted_quality": "GOOD", "quality_confidence": 0.82}
SAMPLE_CRITERIA = '{"concept_marks_weight":3,"reasoning_marks_weight":2,"total_marks":10}'


class TestParseEvaluationCriteria:
    def test_valid_json(self):
        result = parse_evaluation_criteria('{"total_marks": 15}')
        assert result["total_marks"] == 15

    def test_empty_string_returns_defaults(self):
        result = parse_evaluation_criteria("")
        assert result["total_marks"] == 10

    def test_none_returns_defaults(self):
        result = parse_evaluation_criteria(None)
        assert isinstance(result, dict)
        assert "concept_marks_weight" in result

    def test_invalid_json_returns_defaults(self):
        result = parse_evaluation_criteria("{bad json}")
        assert result["total_marks"] == 10


class TestPartialCredit:
    def test_returns_expected_keys(self):
        result = allocate_partial_credit(
            SAMPLE_M1, SAMPLE_WEIGHT, SAMPLE_DIFF, SAMPLE_QUALITY, SAMPLE_CRITERIA
        )
        for key in ("concept_marks", "reasoning_marks", "explanation_marks",
                    "organization_marks", "relevance_marks", "completeness_marks",
                    "penalty_marks", "normalized_score", "scaled_score", "total_marks", "score_display"):
            assert key in result, f"Missing key: {key}"

    def test_scaled_score_within_range(self):
        result = allocate_partial_credit(
            SAMPLE_M1, SAMPLE_WEIGHT, SAMPLE_DIFF, SAMPLE_QUALITY, SAMPLE_CRITERIA
        )
        assert 0 <= result["scaled_score"] <= result["total_marks"]

    def test_normalized_score_within_0_5(self):
        result = allocate_partial_credit(
            SAMPLE_M1, SAMPLE_WEIGHT, SAMPLE_DIFF, SAMPLE_QUALITY, SAMPLE_CRITERIA
        )
        assert 0 <= result["normalized_score"] <= 5.0

    def test_no_penalty_without_contradiction(self):
        m1 = {**SAMPLE_M1, "contradiction_status": "NONE"}
        result = allocate_partial_credit(m1, SAMPLE_WEIGHT, SAMPLE_DIFF, SAMPLE_QUALITY, SAMPLE_CRITERIA)
        assert result["penalty_marks"] == 0.0

    def test_penalty_applied_on_major_contradiction(self):
        m1 = {**SAMPLE_M1, "contradiction_status": "MAJOR"}
        result = allocate_partial_credit(m1, SAMPLE_WEIGHT, SAMPLE_DIFF, SAMPLE_QUALITY, SAMPLE_CRITERIA)
        assert result["penalty_marks"] < 0.0

    def test_score_display_format(self):
        result = allocate_partial_credit(
            SAMPLE_M1, SAMPLE_WEIGHT, SAMPLE_DIFF, SAMPLE_QUALITY, SAMPLE_CRITERIA
        )
        assert "/" in result["score_display"]

    def test_mark_scaling(self):
        """Test: (normalized_score / 5) * total_marks == scaled_score"""
        result = allocate_partial_credit(
            SAMPLE_M1, SAMPLE_WEIGHT, SAMPLE_DIFF, SAMPLE_QUALITY, SAMPLE_CRITERIA
        )
        expected = round((result["normalized_score"] / 5.0) * result["total_marks"], 4)
        assert abs(result["scaled_score"] - expected) < 0.01
