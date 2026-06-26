"""
concept_coverage.py
Detect which key concepts are present or missing in the student's answer.

Training: keywords are provided from the dataset.
Prediction: concepts are auto-extracted from question + scheme + evaluation_criteria
            using KeyBERT, then matched semantically.
"""
import numpy as np
from keybert import KeyBERT
from sentence_transformers import SentenceTransformer
from src.module1.semantic_similarity import get_model, cosine_similarity
from loguru import logger

_kw_model = None
MATCH_THRESHOLD = 0.6   # cosine threshold for concept match


def get_kw_model():
    global _kw_model
    if _kw_model is None:
        logger.info("Loading KeyBERT model...")
        _kw_model = KeyBERT(model=get_model())
    return _kw_model


def extract_concepts(text: str, top_n: int = 10) -> list[str]:
    """Auto-extract key concepts from text using KeyBERT."""
    if not text:
        return []
    kw_model = get_kw_model()
    keywords = kw_model.extract_keywords(
        text, keyphrase_ngram_range=(1, 2), stop_words="english", top_n=top_n
    )
    return [kw for kw, _ in keywords]


def parse_keywords(raw_keywords) -> list[str]:
    """Parse keyword string from dataset (comma-separated or list)."""
    if not raw_keywords:
        return []
    if isinstance(raw_keywords, list):
        return [k.strip() for k in raw_keywords if k.strip()]
    return [k.strip() for k in str(raw_keywords).split(",") if k.strip()]


def compute_concept_coverage(
    student_answer: str,
    concepts: list[str],
) -> dict:
    """
    For each expected concept, check whether the student answer covers it
    via semantic similarity.

    Returns:
        concepts_present       (list)
        concepts_missing       (list)
        concept_coverage_ratio (float 0-1)
    """
    if not concepts:
        return {
            "concepts_present": [],
            "concepts_missing": [],
            "concept_coverage_ratio": 0.0,
        }

    sbert = get_model()
    answer_emb = sbert.encode([student_answer], convert_to_numpy=True)[0]
    concept_embs = sbert.encode(concepts, convert_to_numpy=True)

    present, missing = [], []
    for concept, concept_emb in zip(concepts, concept_embs):
        sim = cosine_similarity(answer_emb, concept_emb)
        if sim >= MATCH_THRESHOLD:
            present.append(concept)
        else:
            missing.append(concept)

    ratio = len(present) / len(concepts) if concepts else 0.0

    return {
        "concepts_present": present,
        "concepts_missing": missing,
        "concept_coverage_ratio": round(ratio, 4),
    }


def get_concepts_for_prediction(question: str, scheme: str, evaluation_criteria: str) -> list[str]:
    """Auto-extract concepts when keywords are not available (prediction phase)."""
    combined_text = f"{question} {scheme} {evaluation_criteria}"
    return extract_concepts(combined_text, top_n=12)
