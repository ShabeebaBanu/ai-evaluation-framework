"""
test_module3_independent.py
════════════════════════════════════════════════════════════════
Independent test script for Module 3.
Tests all three Module 3 sub-components independently:
  1. Feedback Generator  (FLAN-T5-Small)
  2. Consistency Engine  (SBERT + cosine similarity)
  3. Fairness Verifier   (rule-based, 4 rules)
  4. Full Explainer      (end-to-end Module 3)

Module 3 does not train ML models.
It uses:
  - A pre-trained FLAN-T5-Small model for feedback (HuggingFace)
  - A JSON history file for consistency (built at runtime)
  - Hard-coded fairness rules

Outputs:
    outputs/module3_test/module3_test_report.json
    outputs/module3_test/module3_sample_output.json
    models/module3/answer_history.json  (seeded during test)

Usage:
    python tests/module3/test_module3_independent.py
════════════════════════════════════════════════════════════════
"""

import sys
import json
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from loguru import logger
from src.utils.config_loader import Config

OUT_DIR = Path("outputs/module3_test")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Sample inputs mimicking Module 1 and Module 2 outputs ────
SAMPLE_QUESTION = (
    "Explain the Balanced Scorecard framework and its four perspectives."
)

SAMPLE_ANSWER = (
    "The Balanced Scorecard is a strategic planning and management system. "
    "It includes four perspectives: Financial, Customer, Internal Business "
    "Processes, and Learning and Growth. Because it balances financial and "
    "non-financial measures, organisations can align their activities with "
    "their vision. Therefore, managers can monitor performance holistically."
)

SAMPLE_M1_OUTPUT = {
    "semantic_similarity_score": 0.78,
    "concept_coverage_ratio":    0.68,
    "reasoning_score":           0.62,
    "reasoning_quality":         "GOOD",
    "contradiction_score":       0.09,
    "contradiction_status":      "NONE",
    "contradiction_details":     [],
    "concepts_present":          ["balanced scorecard", "financial perspective", "customer"],
    "concepts_missing":          ["learning and growth", "kaplan norton"],
    "grammar_score":             0.87,
    "spelling_score":            0.91,
    "token_count":               85,
    "difficulty_level":          "MEDIUM",
}

SAMPLE_M2_OUTPUT = {
    "predicted_quality":   "GOOD",
    "quality_confidence":  0.82,
    "concept_marks":       2.04,
    "reasoning_marks":     1.24,
    "explanation_marks":   1.50,
    "organization_marks":  0.87,
    "relevance_marks":     0.78,
    "completeness_marks":  0.73,
    "penalty_marks":       0.0,
    "normalized_score":    3.70,
    "scaled_score":        3.70,
    "total_marks":         5,
    "score_display":       "3.7 / 5",
}

# Sample for contradiction penalty test
SAMPLE_M1_CONTRADICTION = {**SAMPLE_M1_OUTPUT,
    "contradiction_status": "MAJOR",
    "contradiction_score":  0.82,
}
SAMPLE_M2_CONTRADICTION = {**SAMPLE_M2_OUTPUT,
    "penalty_marks": -1.0,
    "normalized_score": 2.70,
    "scaled_score": 2.70,
    "score_display": "2.7 / 5",
}


def separator(title: str):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


def test_feedback_generator():
    separator("TEST 1 — Feedback Generator (FLAN-T5-Small)")
    from src.module3.feedback_generator import generate_feedback

    feedback = generate_feedback(
        question=SAMPLE_QUESTION,
        student_answer=SAMPLE_ANSWER,
        module1_output=SAMPLE_M1_OUTPUT,
        module2_output=SAMPLE_M2_OUTPUT,
    )

    print(f"\n  Generated Feedback:")
    print(f"  \"{feedback}\"")
    print(f"\n  Length: {len(feedback)} characters")

    assert isinstance(feedback, str), "Feedback must be a string"
    assert len(feedback) > 10, "Feedback is too short — model may not have generated output"
    logger.success(f"Feedback Generator: PASSED")
    return {"feedback": feedback}


def test_consistency_engine():
    separator("TEST 2 — Consistency Engine (SBERT + Cosine Similarity)")
    from src.module3.consistency_engine import add_to_history, check_consistency

    # ── Step 1: Check with empty history ─────────────────────
    result_empty = check_consistency(SAMPLE_ANSWER, 3.7)
    print(f"\n  Empty history check:")
    print(f"    consistency_status: {result_empty['consistency_status']}")
    print(f"    consistency_note:   {result_empty['consistency_note']}")
    assert result_empty["consistency_status"] == "PASS"

    # ── Step 2: Seed history with similar answers ─────────────
    print(f"\n  Seeding history with 3 similar answers...")
    add_to_history(SAMPLE_ANSWER, 3.7, "Q_TEST_1")
    add_to_history(
        "The Balanced Scorecard uses four perspectives to measure performance holistically.",
        3.5, "Q_TEST_2"
    )
    add_to_history(
        "Kaplan and Norton developed the BSC with financial and non-financial measures.",
        3.8, "Q_TEST_3"
    )
    print(f"    3 answers added to history")

    # ── Step 3: Check consistency with consistent score ───────
    result_consistent = check_consistency(SAMPLE_ANSWER, 3.6)
    print(f"\n  Consistent score check (3.6 vs avg ~3.67):")
    print(f"    consistency_status:  {result_consistent['consistency_status']}")
    print(f"    consistency_note:    {result_consistent['consistency_note']}")
    print(f"    similar_answers found: {len(result_consistent.get('similar_answers', []))}")

    # ── Step 4: Check with inconsistent score ─────────────────
    result_inconsistent = check_consistency(SAMPLE_ANSWER, 0.5)
    print(f"\n  Inconsistent score check (0.5 vs avg ~3.67):")
    print(f"    consistency_status: {result_inconsistent['consistency_status']}")
    print(f"    consistency_note:   {result_inconsistent['consistency_note']}")

    assert result_inconsistent["consistency_status"] in ("WARNING", "FAIL"), \
        "Should flag inconsistency for a score far from historical average"

    logger.success("Consistency Engine: PASSED")
    return {
        "empty_check": result_empty,
        "consistent_check": result_consistent,
        "inconsistent_check": result_inconsistent,
    }


def test_fairness_verifier():
    separator("TEST 3 — Fairness Verifier (4 Rule-Based Checks)")
    from src.module3.fairness_verifier import verify_fairness

    # ── Test 1: Valid inputs — should PASS all 4 rules ────────
    result_pass = verify_fairness(SAMPLE_M1_OUTPUT, SAMPLE_M2_OUTPUT)
    print(f"\n  Valid input test:")
    print(f"    fairness_status: {result_pass['fairness_status']}")
    for rule in result_pass["fairness_report"]:
        status_icon = "✓" if rule["passed"] else "✗"
        print(f"    {status_icon} {rule['rule']}: {'PASSED' if rule['passed'] else 'FAILED — ' + rule['message']}")

    # ── Test 2: Contradiction penalty without contradiction ────
    m1_no_contra = {**SAMPLE_M1_OUTPUT, "contradiction_status": "NONE"}
    m2_with_penalty = {**SAMPLE_M2_OUTPUT, "penalty_marks": -1.0}
    result_penalty = verify_fairness(m1_no_contra, m2_with_penalty)
    print(f"\n  Penalty without contradiction test:")
    print(f"    fairness_status: {result_penalty['fairness_status']}")
    penalty_rule = next(r for r in result_penalty["fairness_report"]
                        if r["rule"] == "penalty_only_if_contradiction")
    print(f"    penalty_only_if_contradiction: {'PASSED' if penalty_rule['passed'] else 'FAILED (correct — should fail)'}")

    # ── Test 3: Score out of range ─────────────────────────────
    m2_out_of_range = {**SAMPLE_M2_OUTPUT, "scaled_score": 99.0}
    result_range = verify_fairness(SAMPLE_M1_OUTPUT, m2_out_of_range)
    print(f"\n  Out-of-range score test:")
    print(f"    fairness_status: {result_range['fairness_status']}")

    assert result_pass["fairness_status"] == "PASS", "Valid input should pass all rules"
    assert not penalty_rule["passed"], "Penalty without contradiction should fail rule"
    assert result_range["fairness_status"] in ("WARNING", "FAIL"), "Out-of-range score should fail"

    logger.success("Fairness Verifier: PASSED")
    return {
        "valid_test":      result_pass,
        "penalty_test":    result_penalty,
        "range_test":      result_range,
    }


def test_full_explainer():
    separator("TEST 4 — Full Module 3 Explainer (End-to-End)")
    from src.module3.explainer import explain
    cfg = Config.get()

    result = explain(
        question=SAMPLE_QUESTION,
        student_answer=SAMPLE_ANSWER,
        module1_output=SAMPLE_M1_OUTPUT,
        module2_output=SAMPLE_M2_OUTPUT,
        question_id="TEST_Q1",
        cfg=cfg,
    )

    expected_keys = [
        "feedback",
        "missing_concepts",
        "consistency_status",
        "consistency_note",
        "fairness_status",
        "fairness_report",
        "explainability_summary",
    ]

    print(f"\n  Module 3 Full Output:")
    for key in expected_keys:
        val = result.get(key, "MISSING")
        if isinstance(val, list):
            print(f"    {key}: {val[:3]}")
        elif isinstance(val, dict):
            print(f"    {key}: {{...}}")
        else:
            print(f"    {key}: {str(val)[:100]}")

    missing_keys = [k for k in expected_keys if k not in result]
    assert not missing_keys, f"Missing output keys: {missing_keys}"
    assert result["consistency_status"] in ("PASS", "WARNING", "FAIL")
    assert result["fairness_status"] in ("PASS", "WARNING", "FAIL")
    assert len(result["feedback"]) > 0

    logger.success("Full Module 3 Explainer: PASSED")
    return result


def verify_history_file():
    separator("VERIFY — answer_history.json created")
    history_path = Path("models/module3/answer_history.json")
    if history_path.exists():
        with open(history_path) as f:
            history = json.load(f)
        print(f"  History file: {history_path}")
        print(f"  Records in history: {len(history)}")
        if history:
            print(f"  Sample record:")
            sample = history[0]
            print(f"    question_id:    {sample.get('question_id')}")
            print(f"    score:          {sample.get('score')}")
            print(f"    answer_preview: {sample.get('answer_preview', '')[:60]}")
            print(f"    embedding_dims: {len(sample.get('embedding', []))}")
        logger.success("History file: EXISTS ✓")
        return True
    else:
        logger.warning("History file does not exist yet")
        return False


def main():
    print("\n" + "█"*60)
    print("  MODULE 3 INDEPENDENT TEST")
    print("  Explainable Feedback and Consistency Analysis")
    print("█"*60)
    print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"\n  Note: Module 3 uses pre-trained models only.")
    print(f"  No ML training is required for this module.")

    report = {
        "module":    "Module 3",
        "test_date": datetime.now().isoformat(),
        "tests":     {},
        "overall":   "PENDING"
    }

    tests = [
        ("feedback_generator",  test_feedback_generator),
        ("consistency_engine",  test_consistency_engine),
        ("fairness_verifier",   test_fairness_verifier),
        ("full_explainer",      test_full_explainer),
    ]

    passed = 0
    full_result = None

    for name, fn in tests:
        try:
            result = fn()
            report["tests"][name] = {"status": "PASSED"}
            passed += 1
            if name == "full_explainer":
                full_result = result
        except Exception as e:
            logger.error(f"{name}: FAILED — {e}")
            report["tests"][name] = {"status": "FAILED", "error": str(e)}

    # Verify history file
    verify_history_file()

    report["overall"] = "PASSED" if passed == len(tests) else f"PARTIAL ({passed}/{len(tests)})"

    # Save reports
    report_path = OUT_DIR / "module3_test_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    if full_result:
        sample_path = OUT_DIR / "module3_sample_output.json"
        with open(sample_path, "w") as f:
            json.dump({
                k: v for k, v in full_result.items()
                if k != "similar_answers"
            }, f, indent=2, default=str)
        print(f"\n  Sample output saved: {sample_path}")

    separator("SUMMARY")
    print(f"  Tests passed:    {passed} / {len(tests)}")
    print(f"  Overall:         {report['overall']}")
    print(f"  Report saved:    {report_path}")
    print(f"\n  No model files created (pre-trained models used)")
    print(f"  History file:    models/module3/answer_history.json")

    if passed == len(tests):
        logger.success("MODULE 3 INDEPENDENT TEST: ALL PASSED ✓")
    else:
        logger.warning(f"MODULE 3: {len(tests)-passed} test(s) failed")


if __name__ == "__main__":
    main()
