"""
consistency_engine.py
Compare the current answer against similar historical answers to ensure
fairness and consistency using Sentence Embeddings + Cosine Similarity.
"""
import json
import numpy as np
from pathlib import Path
from loguru import logger
from src.module1.semantic_similarity import get_model, cosine_similarity
from src.utils.config_loader import Config

_HISTORY_FILE = Path("models/module3/answer_history.json")


def _load_history() -> list[dict]:
    if not _HISTORY_FILE.exists():
        return []
    with open(_HISTORY_FILE, "r") as f:
        return json.load(f)


def _save_history(history: list[dict]) -> None:
    _HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(_HISTORY_FILE, "w") as f:
        json.dump(history, f, indent=2)


def add_to_history(student_answer: str, score: float, question_id: str = "") -> None:
    """Add a scored answer to the history store."""
    sbert = get_model()
    emb = sbert.encode([student_answer], convert_to_numpy=True)[0].tolist()
    history = _load_history()
    history.append({
        "question_id": question_id,
        "answer_preview": student_answer[:100],
        "score": score,
        "embedding": emb,
    })
    _save_history(history)


def check_consistency(student_answer: str, current_score: float) -> dict:
    """
    Find similar historical answers and check if the current score is consistent.

    Returns:
        consistency_status  (PASS | WARNING | FAIL)
        similar_answers     (list of close matches)
        consistency_note    (str)
    """
    cfg = Config.get()
    threshold = cfg["models"]["module3"]["consistency_threshold"]

    history = _load_history()
    if not history:
        return {
            "consistency_status": "PASS",
            "similar_answers": [],
            "consistency_note": "No historical answers available for comparison.",
        }

    sbert = get_model()
    current_emb = sbert.encode([student_answer], convert_to_numpy=True)[0]

    similar = []
    for record in history:
        hist_emb = np.array(record["embedding"], dtype=np.float32)
        sim = cosine_similarity(current_emb, hist_emb)
        if sim >= threshold:
            similar.append({
                "similarity": round(sim, 4),
                "historical_score": record["score"],
                "answer_preview": record["answer_preview"],
            })

    if not similar:
        return {
            "consistency_status": "PASS",
            "similar_answers": [],
            "consistency_note": "No closely similar answers found; consistency cannot be verified.",
        }

    similar.sort(key=lambda x: x["similarity"], reverse=True)
    historical_scores = [s["historical_score"] for s in similar]
    avg_hist_score = np.mean(historical_scores)
    score_diff = abs(current_score - avg_hist_score)

    if score_diff <= 0.5:
        status = "PASS"
        note = f"Score is consistent with {len(similar)} similar historical answers (avg: {avg_hist_score:.2f})."
    elif score_diff <= 1.0:
        status = "WARNING"
        note = f"Score differs by {score_diff:.2f} from similar answers (avg: {avg_hist_score:.2f}). Review recommended."
    else:
        status = "FAIL"
        note = f"Score differs significantly ({score_diff:.2f}) from similar answers (avg: {avg_hist_score:.2f}). Manual review required."

    return {
        "consistency_status": status,
        "similar_answers": similar[:3],
        "consistency_note": note,
    }
