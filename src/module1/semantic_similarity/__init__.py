"""Semantic similarity exports backed by the Cleanstream Module 1 implementation."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from src.module1.semantic_similarity.semantic_similarity import (
    SemanticSimilarityEngine,
    SentenceBertSimilarityEngine,
    add_semantic_similarity_columns,
    build_semantic_summary,
    build_similarity_engine,
)


@lru_cache(maxsize=1)
def _sentence_bert_engine() -> SentenceBertSimilarityEngine:
    return SentenceBertSimilarityEngine()


def get_model():
    """Return the Cleanstream Sentence-BERT model for modules that need embeddings."""
    return _sentence_bert_engine().model


def cosine_similarity(vec_a, vec_b) -> float:
    """Return cosine similarity between two embedding vectors."""
    a = np.asarray(vec_a, dtype=np.float32)
    b = np.asarray(vec_b, dtype=np.float32)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


def compute_semantic_similarity(student_answer: str, reference: str) -> float:
    """Team-facing helper for scoring two texts with Cleanstream Sentence-BERT."""
    return _sentence_bert_engine().similarity(student_answer, reference)


def encode_texts(texts: list[str]):
    """Return Cleanstream Sentence-BERT embeddings."""
    return get_model().encode(texts, normalize_embeddings=True)


__all__ = [
    "SemanticSimilarityEngine",
    "SentenceBertSimilarityEngine",
    "add_semantic_similarity_columns",
    "build_semantic_summary",
    "build_similarity_engine",
    "compute_semantic_similarity",
    "cosine_similarity",
    "encode_texts",
    "get_model",
]
