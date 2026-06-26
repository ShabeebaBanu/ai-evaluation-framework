"""
fairness_verifier.py
Validate partial marks, penalties, weights, and difficulty adjustments for fairness.
"""
from loguru import logger


FAIRNESS_RULES = [
    {
        "rule": "scaled_score_within_range",
        "check": lambda m1, m2: 0 <= m2.get("scaled_score", 0) <= m2.get("total_marks", 10),
        "message": "Scaled score is outside the valid range [0, total_marks].",
    },
    {
        "rule": "no_excess_penalty",
        "check": lambda m1, m2: m2.get("penalty_marks", 0) >= -2.0,
        "message": "Penalty marks exceed the allowable limit (-2.0).",
    },
    {
        "rule": "penalty_only_if_contradiction",
        "check": lambda m1, m2: not (m2.get("penalty_marks", 0) < 0 and m1.get("contradiction_status") == "NONE"),
        "message": "Penalty applied but no contradiction detected.",
    },
    {
        "rule": "quality_score_alignment",
        "check": lambda m1, m2: _check_quality_alignment(m1, m2),
        "message": "Quality label (EXCELLENT) inconsistent with low score.",
    },
]


def _check_quality_alignment(m1: dict, m2: dict) -> bool:
    quality = m2.get("predicted_quality", "BASIC")
    score = m2.get("normalized_score", 0)
    if quality == "EXCELLENT" and score < 3.0:
        return False
    if quality == "NO_RESPONSE" and score > 1.5:
        return False
    return True


def verify_fairness(module1_output: dict, module2_output: dict) -> dict:
    """
    Run all fairness rules and return a report.

    Returns:
        fairness_status    (PASS | WARNING | FAIL)
        fairness_report    (list of rule results)
    """
    report = []
    failures = 0
    warnings = 0

    for rule in FAIRNESS_RULES:
        try:
            passed = rule["check"](module1_output, module2_output)
        except Exception as e:
            passed = False
            logger.warning(f"Fairness rule '{rule['rule']}' threw an error: {e}")

        entry = {
            "rule": rule["rule"],
            "passed": passed,
            "message": "" if passed else rule["message"],
        }
        report.append(entry)
        if not passed:
            failures += 1

    if failures == 0:
        status = "PASS"
    elif failures <= 1:
        status = "WARNING"
    else:
        status = "FAIL"

    return {
        "fairness_status": status,
        "fairness_report": report,
    }
