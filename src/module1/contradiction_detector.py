"""
contradiction_detector.py
Detect contradictions in student answers using DeBERTa-v3 NLI.
Compares pairs of sentences within the answer and against the scheme.
"""
from transformers import pipeline
from loguru import logger
from src.utils.config_loader import Config
import itertools

_nli_pipeline = None


def get_nli():
    global _nli_pipeline
    if _nli_pipeline is None:
        cfg = Config.get()
        model_name = cfg["models"]["module1"]["nli_model"]
        logger.info(f"Loading NLI model: {model_name}")
        _nli_pipeline = pipeline(
            "text-classification",
            model=model_name,
            top_k=None,
        )
    return _nli_pipeline


def _get_label_scores(result: list[dict]) -> dict:
    """Convert NLI pipeline output to {label: score} dict."""
    return {item["label"].lower(): item["score"] for item in result}


def check_sentence_pair(premise: str, hypothesis: str) -> dict:
    """Run NLI on a sentence pair and return contradiction score."""
    nli = get_nli()
    output = nli(f"{premise} [SEP] {hypothesis}")
    scores = _get_label_scores(output[0])
    return {
        "contradiction_score": round(scores.get("contradiction", 0.0), 4),
        "entailment_score": round(scores.get("entailment", 0.0), 4),
        "neutral_score": round(scores.get("neutral", 0.0), 4),
    }


def detect_contradictions(student_answer: str, scheme: str, threshold: float = 0.6) -> dict:
    """
    Check for:
    1. Internal contradictions within the student answer (sentence pairs).
    2. Contradictions between student answer and scheme.

    Returns:
        contradiction_score   (float 0-1)
        contradiction_status  (str: NONE | MINOR | MAJOR)
        contradiction_details (list of dicts)
    """
    from spacy.lang.en import English
    nlp = English()
    nlp.add_pipe("sentencizer")

    answer_doc = nlp(student_answer)
    answer_sents = [s.text.strip() for s in answer_doc.sents if len(s.text.strip()) > 10]

    details = []
    max_score = 0.0

    # 1. Internal contradiction check (pairs within the answer)
    for s1, s2 in itertools.combinations(answer_sents[:8], 2):  # limit to 8 sents for speed
        result = check_sentence_pair(s1, s2)
        score = result["contradiction_score"]
        if score >= threshold:
            details.append({
                "type": "internal",
                "sentence_1": s1,
                "sentence_2": s2,
                "score": score,
            })
            max_score = max(max_score, score)

    # 2. Answer vs scheme contradiction
    scheme_doc = nlp(scheme)
    scheme_sents = [s.text.strip() for s in scheme_doc.sents if len(s.text.strip()) > 10]
    for a_sent in answer_sents[:5]:
        for s_sent in scheme_sents[:5]:
            result = check_sentence_pair(a_sent, s_sent)
            score = result["contradiction_score"]
            if score >= threshold:
                details.append({
                    "type": "vs_scheme",
                    "answer_sentence": a_sent,
                    "scheme_sentence": s_sent,
                    "score": score,
                })
                max_score = max(max_score, score)

    if max_score >= 0.75:
        status = "MAJOR"
    elif max_score >= threshold:
        status = "MINOR"
    else:
        status = "NONE"

    return {
        "contradiction_score": round(max_score, 4),
        "contradiction_status": status,
        "contradiction_details": details,
    }
