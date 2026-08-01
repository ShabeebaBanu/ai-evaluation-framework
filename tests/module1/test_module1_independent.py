"""
test_module1_independent.py
════════════════════════════════════════════════════════════════
Independent test script for Module 1.
Tests every sub-component of Module 1 with sample inputs,
prints results to console, and saves evidence to:
    outputs/module1_test/module1_test_report.json

Usage:
    python tests/module1/test_module1_independent.py

No trained ML models required — Module 1 uses pre-trained
HuggingFace models (SBERT, DeBERTa) that load automatically.
════════════════════════════════════════════════════════════════
"""

import sys
import json
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from loguru import logger
from src.utils.config_loader import Config

OUT_DIR = Path("outputs/module1_test")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Sample test inputs ────────────────────────────────────────
SAMPLE_QUESTION = (
    "Explain the Balanced Scorecard framework and its four perspectives."
)

SAMPLE_ANSWER = (
    "The Balanced Scorecard is a strategic planning and management system "
    "developed by Kaplan and Norton. It includes four perspectives: Financial, "
    "Customer, Internal Business Processes, and Learning and Growth. "
    "Because it balances financial and non-financial measures, organisations "
    "can use it to align business activities with their vision and strategy. "
    "Therefore, it helps managers monitor performance across different dimensions "
    "rather than focusing solely on financial outcomes."
)

SAMPLE_SCHEME = (
    "Balanced Scorecard: strategic management tool by Kaplan and Norton. "
    "Four perspectives: Financial (profitability, revenue), Customer (satisfaction, "
    "retention), Internal Processes (efficiency, quality), Learning and Growth "
    "(employee skills, innovation). Aligns strategy with operational goals. "
    "Used to measure performance holistically."
)

SAMPLE_CRITERIA = json.dumps({
    "concept_marks_weight": 3,
    "reasoning_marks_weight": 2,
    "explanation_depth_weight": 2,
    "organization_weight": 1,
    "relevance_weight": 1,
    "completeness_weight": 1,
    "contradiction_penalty": -1,
    "total_marks": 5
})

SAMPLE_KEYWORDS = "balanced scorecard, kaplan norton, financial perspective, customer perspective, internal processes, learning growth"

DIFFICULTY = "MEDIUM"
QUESTION_ID = "TEST_Q1"


def separator(title: str):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


def print_result(key: str, value):
    if isinstance(value, list):
        print(f"  {key}:")
        for item in value[:5]:
            print(f"    - {item}")
    elif isinstance(value, dict):
        print(f"  {key}: (dict)")
    else:
        print(f"  {key}: {value}")


def test_preprocessor():
    separator("TEST 1 — Preprocessor (spaCy)")
    from src.module1.preprocessor import preprocess
    result = preprocess(SAMPLE_ANSWER)
    print_result("cleaned_text (first 80 chars)", result["cleaned_text"][:80])
    print_result("token_count", result["token_count"])
    print_result("tokens (first 10)", result["tokens"][:10])
    assert result["token_count"] > 0, "Token count should be > 0"
    assert result["cleaned_text"], "Cleaned text should not be empty"
    logger.success("Preprocessor: PASSED")
    return result


def test_semantic_similarity():
    separator("TEST 2 — Semantic Similarity (SBERT all-MiniLM-L6-v2)")
    from src.module1.semantic_similarity import compute_semantic_similarity
    score = compute_semantic_similarity(SAMPLE_ANSWER, SAMPLE_SCHEME)
    print_result("semantic_similarity_score", score)
    assert 0.0 <= score <= 1.0, f"Score must be in [0,1], got {score}"
    logger.success(f"Semantic Similarity: PASSED (score={score})")
    return {"semantic_similarity_score": score}


def test_concept_coverage():
    separator("TEST 3 — Concept Coverage (KeyBERT + SBERT)")
    from src.module1.concept_coverage import (
        compute_concept_coverage,
        parse_keywords,
        get_concepts_for_prediction,
    )
    concepts_from_keywords = parse_keywords(SAMPLE_KEYWORDS)
    print_result("concepts from keywords", concepts_from_keywords)

    concepts_auto = get_concepts_for_prediction(
        SAMPLE_QUESTION, SAMPLE_SCHEME, SAMPLE_CRITERIA
    )
    print_result("concepts auto-extracted", concepts_auto)

    coverage = compute_concept_coverage(SAMPLE_ANSWER, concepts_from_keywords)
    print_result("concepts_present", coverage["concepts_present"])
    print_result("concepts_missing", coverage["concepts_missing"])
    print_result("concept_coverage_ratio", coverage["concept_coverage_ratio"])

    assert 0.0 <= coverage["concept_coverage_ratio"] <= 1.0
    logger.success(f"Concept Coverage: PASSED (ratio={coverage['concept_coverage_ratio']})")
    return coverage


def test_reasoning():
    separator("TEST 4 — Reasoning Quality Detector")
    from src.module1.reasoning_detector import evaluate_reasoning
    result = evaluate_reasoning(SAMPLE_ANSWER, SAMPLE_QUESTION)
    print_result("reasoning_score", result["reasoning_score"])
    print_result("reasoning_quality", result["reasoning_quality"])
    print_result("reasoning_steps", result["reasoning_steps"])

    assert result["reasoning_quality"] in ("POOR", "BASIC", "GOOD", "STRONG")
    assert 0.0 <= result["reasoning_score"] <= 1.0
    logger.success(f"Reasoning Detector: PASSED (quality={result['reasoning_quality']})")
    return result


def test_contradiction():
    separator("TEST 5 — Contradiction Detector (DeBERTa NLI)")
    from src.module1.contradiction_detector import detect_contradictions

    # Normal answer — should be NONE
    result_normal = detect_contradictions(SAMPLE_ANSWER, SAMPLE_SCHEME)
    print_result("contradiction_status (normal answer)", result_normal["contradiction_status"])
    print_result("contradiction_score  (normal answer)", result_normal["contradiction_score"])

    # Contradictory answer — should detect contradiction
    contradictory = (
        "The Balanced Scorecard only uses financial measures. "
        "It does not include any non-financial perspectives. "
        "However, it was designed by Kaplan and Norton to include "
        "all types of measures including non-financial ones."
    )
    result_contra = detect_contradictions(contradictory, SAMPLE_SCHEME)
    print_result("contradiction_status (contradictory answer)", result_contra["contradiction_status"])
    print_result("contradiction_score  (contradictory answer)", result_contra["contradiction_score"])

    assert result_normal["contradiction_status"] in ("NONE", "MINOR", "MAJOR")
    logger.success(f"Contradiction Detector: PASSED (normal={result_normal['contradiction_status']})")
    return result_normal


def test_full_analyzer():
    separator("TEST 6 — Full Module 1 Analyzer (end-to-end)")
    cfg = Config.get()
    from src.module1 import analyzer

    result = analyzer.analyze(
        question=SAMPLE_QUESTION,
        student_answer=SAMPLE_ANSWER,
        scheme=SAMPLE_SCHEME,
        evaluation_criteria=SAMPLE_CRITERIA,
        difficulty_level=DIFFICULTY,
        keywords=SAMPLE_KEYWORDS,
        training_mode=True,
        question_id=QUESTION_ID,
        cfg=cfg,
    )

    expected_keys = [
        "semantic_similarity_score",
        "concept_coverage_ratio",
        "reasoning_score",
        "contradiction_score",
        "concepts_present",
        "concepts_missing",
        "reasoning_quality",
        "contradiction_status",
        "grammar_score",
        "spelling_score",
        "token_count",
        "difficulty_level",
    ]

    print("\n  Module 1 Full Output:")
    for key in expected_keys:
        val = result.get(key, "MISSING")
        print(f"    {key}: {val}")

    missing_keys = [k for k in expected_keys if k not in result]
    assert not missing_keys, f"Missing output keys: {missing_keys}"

    logger.success("Full Module 1 Analyzer: PASSED — all expected keys present")
    return result


def main():
    print("\n" + "█"*60)
    print("  MODULE 1 INDEPENDENT TEST")
    print("  Semantic Understanding and Reasoning Extraction")
    print("█"*60)
    print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    report = {
        "module": "Module 1",
        "test_date": datetime.now().isoformat(),
        "sample_question": SAMPLE_QUESTION,
        "tests": {},
        "overall": "PENDING"
    }

    tests = [
        ("preprocessor",         test_preprocessor),
        ("semantic_similarity",  test_semantic_similarity),
        ("concept_coverage",     test_concept_coverage),
        ("reasoning_detector",   test_reasoning),
        ("contradiction_detector", test_contradiction),
        ("full_analyzer",        test_full_analyzer),
    ]

    passed = 0
    for name, fn in tests:
        try:
            result = fn()
            report["tests"][name] = {"status": "PASSED", "result": str(result)[:300]}
            passed += 1
        except Exception as e:
            logger.error(f"{name}: FAILED — {e}")
            report["tests"][name] = {"status": "FAILED", "error": str(e)}

    report["overall"] = "PASSED" if passed == len(tests) else f"PARTIAL ({passed}/{len(tests)})"

    # Save report
    report_path = OUT_DIR / "module1_test_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    separator("SUMMARY")
    print(f"  Tests passed: {passed} / {len(tests)}")
    print(f"  Overall:      {report['overall']}")
    print(f"  Report saved: {report_path}")

    if passed == len(tests):
        logger.success("MODULE 1 INDEPENDENT TEST: ALL PASSED ✓")
    else:
        logger.warning(f"MODULE 1: {len(tests)-passed} test(s) failed")

    return report


if __name__ == "__main__":
    main()
