"""
preprocessor.py
Text cleaning, normalization, tokenization, and lemmatization using spaCy.
"""
import re
import spacy
from loguru import logger

_nlp = None


def get_nlp():
    global _nlp
    if _nlp is None:
        try:
            _nlp = spacy.load("en_core_web_sm")
        except OSError:
            logger.warning("spaCy model 'en_core_web_sm' not found. Run: python -m spacy download en_core_web_sm")
            raise
    return _nlp


def clean_text(text: str) -> str:
    """Basic cleaning: lowercase, remove special chars, extra whitespace."""
    if not text or not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s.,!?;:()\-']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize_and_lemmatize(text: str) -> list[str]:
    """Return list of lemmatized, non-stop, non-punct tokens."""
    nlp = get_nlp()
    doc = nlp(text)
    return [
        token.lemma_
        for token in doc
        if not token.is_stop and not token.is_punct and token.lemma_.strip()
    ]


def preprocess(text: str) -> dict:
    """Full preprocessing pipeline. Returns cleaned text and tokens."""
    cleaned = clean_text(text)
    tokens = tokenize_and_lemmatize(cleaned)
    return {
        "cleaned_text": cleaned,
        "tokens": tokens,
        "token_count": len(tokens),
    }
