"""
semantic_similarity.py
Compute semantic similarity between student answer and scheme/question
using Sentence-BERT (all-MiniLM-L6-v2).
"""
import numpy as np
from sentence_transformers import SentenceTransformer
from loguru import logger
from src.utils.config_loader import Config

_model = None


def get_model():
    global _model
    if _model is None:
        cfg = Config.get()
        model_name = cfg["models"]["module1"]["sbert_model"]
        logger.info(f"Loading Sentence-BERT model: {model_name}")
        _model = SentenceTransformer(model_name)
    return _model


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    denom = (np.linalg.norm(vec_a) * np.linalg.norm(vec_b))
    if denom == 0:
        return 0.0
    return float(np.dot(vec_a, vec_b) / denom)


def compute_semantic_similarity(student_answer: str, reference: str) -> float:
    """
    Compute cosine similarity between student answer and reference (scheme/model answer).
    Returns a float in [0, 1].
    """
    if not student_answer or not reference:
        return 0.0

    model = get_model()
    embeddings = model.encode([student_answer, reference], convert_to_numpy=True)
    score = cosine_similarity(embeddings[0], embeddings[1])
    return round(max(0.0, min(1.0, score)), 4)


def encode_texts(texts: list[str]) -> np.ndarray:
    """Batch encode texts for downstream use."""
    return get_model().encode(texts, convert_to_numpy=True)
