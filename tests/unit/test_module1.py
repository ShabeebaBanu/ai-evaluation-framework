"""
test_module1.py
Unit tests for Module 1: NLU & Reasoning Analysis sub-components.
"""
import pytest
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.module1.preprocessor import clean_text, tokenize_and_lemmatize, preprocess
from src.module1.reasoning_detector import evaluate_reasoning, count_markers, CAUSAL_MARKERS
from src.module1.concept_coverage import compute_concept_coverage, parse_keywords


# ── Preprocessor Tests ──────────────────────────────────────────

class TestPreprocessor:
    def test_clean_text_lowercases(self):
        assert clean_text("Hello World") == "hello world"

    def test_clean_text_removes_special_chars(self):
        result = clean_text("Hello @World! #Test$")
        assert "@" not in result
        assert "#" not in result
        assert "$" not in result

    def test_clean_text_empty_string(self):
        assert clean_text("") == ""

    def test_clean_text_none(self):
        assert clean_text(None) == ""

    def test_preprocess_returns_dict(self):
        result = preprocess("The cat sat on the mat.")
        assert "cleaned_text" in result
        assert "tokens" in result
        assert "token_count" in result

    def test_preprocess_token_count(self):
        result = preprocess("Photosynthesis produces glucose and oxygen.")
        assert result["token_count"] > 0

    def test_tokenize_removes_stopwords(self):
        tokens = tokenize_and_lemmatize("the quick brown fox")
        # "the" is a stopword and should be excluded
        assert "the" not in tokens


# ── Reasoning Detector Tests ────────────────────────────────────

class TestReasoningDetector:
    def test_causal_marker_counting(self):
        text = "Because of this, therefore the result is higher."
        count = count_markers(text, CAUSAL_MARKERS)
        assert count >= 2

    def test_no_reasoning_text(self):
        result = evaluate_reasoning("The sky is blue.", "What color is the sky?")
        assert result["reasoning_score"] >= 0.0
        assert result["reasoning_quality"] in ("POOR", "BASIC", "GOOD", "STRONG")

    def test_strong_reasoning_text(self):
        text = (
            "Because photosynthesis produces glucose, therefore plants can grow. "
            "This leads to oxygen production, which consequently supports animal life. "
            "Due to this process, ecosystems are sustained."
        )
        result = evaluate_reasoning(text, "Explain photosynthesis.")
        assert result["reasoning_score"] > 0.0
        assert len(result["reasoning_steps"]) > 0

    def test_empty_answer(self):
        result = evaluate_reasoning("", "")
        assert result["reasoning_score"] == 0.0
        assert result["reasoning_quality"] == "POOR"


# ── Concept Coverage Tests ──────────────────────────────────────

class TestConceptCoverage:
    def test_parse_keywords_string(self):
        kw = "photosynthesis, glucose, oxygen, chlorophyll"
        result = parse_keywords(kw)
        assert "photosynthesis" in result
        assert len(result) == 4

    def test_parse_keywords_empty(self):
        assert parse_keywords("") == []
        assert parse_keywords(None) == []

    def test_concept_coverage_empty_concepts(self):
        result = compute_concept_coverage("some answer text", [])
        assert result["concept_coverage_ratio"] == 0.0
        assert result["concepts_present"] == []
        assert result["concepts_missing"] == []

    def test_concept_coverage_returns_expected_keys(self):
        result = compute_concept_coverage(
            "Photosynthesis produces oxygen and glucose from sunlight.",
            ["photosynthesis", "oxygen", "nucleus"]
        )
        assert "concepts_present" in result
        assert "concepts_missing" in result
        assert "concept_coverage_ratio" in result
        assert 0.0 <= result["concept_coverage_ratio"] <= 1.0
