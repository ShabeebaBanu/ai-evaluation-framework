"""
grammar_checker.py
Grammar and spelling analysis using language-tool-python.
"""
import language_tool_python
from loguru import logger

_tool = None


def get_tool():
    global _tool
    if _tool is None:
        logger.info("Initialising LanguageTool (first load may take a moment)...")
        _tool = language_tool_python.LanguageTool("en-US")
    return _tool


def analyze_grammar_spelling(text: str) -> dict:
    """
    Check grammar and spelling.
    Returns:
        grammar_score  (float 0-1): 1 = no grammar errors
        spelling_score (float 0-1): 1 = no spelling errors
    """
    if not text or len(text.strip()) == 0:
        return {"grammar_score": 0.0, "spelling_score": 0.0, "total_errors": 0}

    tool = get_tool()
    matches = tool.check(text)

    words = text.split()
    total_words = max(len(words), 1)

    grammar_errors = [m for m in matches if "SPELL" not in m.rule_id]
    spelling_errors = [m for m in matches if "SPELL" in m.rule_id]

    grammar_score = max(0.0, 1.0 - len(grammar_errors) / total_words)
    spelling_score = max(0.0, 1.0 - len(spelling_errors) / total_words)

    return {
        "grammar_score": round(grammar_score, 4),
        "spelling_score": round(spelling_score, 4),
        "total_errors": len(matches),
    }
