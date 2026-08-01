"""
feedback_generator.py
Generate human-readable examiner feedback using FLAN-T5-Small.
"""
from transformers import T5ForConditionalGeneration, T5Tokenizer
from loguru import logger
from src.utils.config_loader import Config
from src.utils.model_utils import resolve_huggingface_snapshot

_model = None
_tokenizer = None
_device = None


def get_model_and_tokenizer():
    global _model, _tokenizer, _device
    if _model is None:
        import torch

        cfg = Config.get()
        model_name = cfg["models"]["module3"]["feedback_model"]
        logger.info(f"Loading FLAN-T5 model: {model_name}")
        cached_path = resolve_huggingface_snapshot(model_name)
        model_source = str(cached_path or model_name)
        try:
            _tokenizer = T5Tokenizer.from_pretrained(
                model_source,
                local_files_only=cached_path is None,
            )
            _model = T5ForConditionalGeneration.from_pretrained(
                model_source,
                local_files_only=cached_path is None,
            )
        except Exception:
            _tokenizer = T5Tokenizer.from_pretrained(model_name)
            _model = T5ForConditionalGeneration.from_pretrained(model_name)
        _device = "cuda" if torch.cuda.is_available() else "cpu"
        _model.to(_device)
        _model.eval()
        logger.info(f"FLAN-T5 feedback model loaded on {_device}.")
    return _model, _tokenizer


def generate_feedback(
    question: str,
    student_answer: str,
    module1_output: dict,
    module2_output: dict,
) -> str:
    """
    Generate examiner-style feedback using FLAN-T5.

    Constructs a structured prompt and returns a concise feedback string.
    """
    model, tokenizer = get_model_and_tokenizer()

    quality = module2_output.get("predicted_quality", "BASIC")
    score = module2_output.get("score_display", "N/A")
    coverage = module1_output.get("concept_coverage_ratio", 0)
    reasoning = module1_output.get("reasoning_quality", "BASIC")
    contradiction = module1_output.get("contradiction_status", "NONE")
    missing = module1_output.get("concepts_missing", [])[:3]
    missing_str = ", ".join(missing) if missing else "none identified"

    prompt = (
        f"You are an examiner. Provide concise constructive feedback for a student answer.\n"
        f"Question: {question[:200]}\n"
        f"Answer Quality: {quality}\n"
        f"Score: {score}\n"
        f"Concept Coverage: {coverage:.0%}\n"
        f"Reasoning Quality: {reasoning}\n"
        f"Contradictions: {contradiction}\n"
        f"Missing Concepts: {missing_str}\n"
        f"Feedback:"
    )

    inputs = tokenizer(prompt, return_tensors="pt", max_length=512, truncation=True)
    if _device:
        inputs = {key: value.to(_device) for key, value in inputs.items()}
    outputs = model.generate(
        **inputs,
        max_new_tokens=150,
        num_beams=4,
        early_stopping=True,
    )
    feedback = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return feedback.strip()
