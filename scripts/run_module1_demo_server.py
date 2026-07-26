"""Small local web server for trying Module 1 in a browser."""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import sys
import tempfile
from urllib.parse import unquote, urlparse

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.module1.concept_coverage.concepts_reference import build_concept_reference_from_model_answers
from src.module1.module1_features import build_module1_features


MODULE1_ROOT = PROJECT_ROOT / "src" / "module1"
STATIC_DIR = MODULE1_ROOT / "web_demo"
MODEL_PATH = PROJECT_ROOT / "models" / "module1" / "concept_coverage_model"
NLI_MODEL_NAME = "MoritzLaurer/deberta-v3-base-mnli-fever-anli"
CONCEPT_GENERATOR_MODEL_NAME = "google/flan-t5-small"


class Module1DemoHandler(BaseHTTPRequestHandler):
    """Serve the demo page and Module 1 preview API."""

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        requested_path = parsed.path
        if requested_path in {"", "/"}:
            requested_path = "/index.html"

        static_path = (STATIC_DIR / unquote(requested_path.lstrip("/"))).resolve()
        if not str(static_path).startswith(str(STATIC_DIR.resolve())):
            self.send_error(403)
            return
        if not static_path.exists() or static_path.is_dir():
            self.send_error(404)
            return

        content_type, _ = mimetypes.guess_type(static_path)
        body = static_path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type or "application/octet-stream")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/api/module1-preview":
            self.send_error(404)
            return

        try:
            payload = self.read_json_payload()
            response = run_module1_preview(payload)
        except ValueError as exc:
            self.write_json({"error": str(exc)}, status=400)
            return
        except Exception as exc:  # pragma: no cover - surfaced clearly in the UI.
            self.write_json({"error": f"Module 1 failed: {exc}"}, status=500)
            return

        self.write_json(response)

    def read_json_payload(self) -> dict[str, object]:
        length = int(self.headers.get("Content-Length", "0"))
        raw_body = self.rfile.read(length).decode("utf-8")
        try:
            payload = json.loads(raw_body)
        except json.JSONDecodeError as exc:
            raise ValueError("Request body must be valid JSON.") from exc
        if not isinstance(payload, dict):
            raise ValueError("Request body must be a JSON object.")
        return payload

    def write_json(self, payload: dict[str, object], status: int = 200) -> None:
        body = json.dumps(payload, indent=2, ensure_ascii=True).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
        print(f"[module1-demo] {self.address_string()} {format % args}")


def run_module1_preview(payload: dict[str, object]) -> dict[str, object]:
    student_answer = str(payload.get("student_answer", "")).strip()
    model_answer = str(payload.get("model_answer", "")).strip()
    question = str(payload.get("question", "")).strip() or "What is the concept?"
    requested_path = str(payload.get("processing_path", "")).strip().lower()
    reasoning_requirement = str(payload.get("reasoning_requirement", "auto")).strip().lower()
    if requested_path not in {"nli", "llm", "fallback"}:
        use_trained_model = bool(payload.get("use_trained_model", True))
        requested_path = "nli" if use_trained_model else "fallback"
    if reasoning_requirement not in {"auto", "required", "not_required"}:
        reasoning_requirement = "auto"

    if not student_answer:
        raise ValueError("Student answer is required.")
    if not model_answer:
        raise ValueError("Schema / model answer is required.")

    demo_row = {
        "question_id": "DEMO_Q1",
        "question": question,
        "synthetic_answer": student_answer,
        "scheme": model_answer,
        "ai_score": 3.0,
    }
    dataframe = pd.DataFrame([demo_row])
    concepts = build_concept_reference_from_model_answers(
        pd.DataFrame(
            [
                {
                    "question_id": "DEMO_Q1",
                    "question": question,
                    "model_answer": model_answer,
                }
            ]
        )
    )
    if concepts.empty:
        raise ValueError("Schema / model answer must contain at least one concept or sentence.")

    concept_backend = {
        "nli": "nli",
        "llm": "trained-llm",
        "fallback": "weak-score",
    }[requested_path]
    concept_source = "generated" if requested_path == "nli" else "reference"
    reasoning_backend = {
        "nli": "nli",
        "llm": "trained-llm",
        "fallback": "rule-based",
    }[requested_path]
    contradiction_backend = "nli" if requested_path == "nli" else "rule-based"
    similarity_backend = "sentence-bert" if requested_path in {"nli", "llm"} else "tfidf"
    with tempfile.TemporaryDirectory(prefix="cleanstream_module1_demo_") as temp_dir:
        concept_reference = Path(temp_dir) / "concepts.csv"
        generated_concepts = Path(temp_dir) / "generated_concepts.csv"
        question_requirements = Path(temp_dir) / "question_requirements.csv"
        concepts.to_csv(concept_reference, index=False)
        if reasoning_requirement != "auto":
            pd.DataFrame(
                [
                    {
                        "question_id": "DEMO_Q1",
                        "reasoning_required": reasoning_requirement == "required",
                        "reasoning_expected_type": (
                            "descriptive_explanation"
                            if reasoning_requirement == "required"
                            else "not_required"
                        ),
                        "reasoning_notes": "Selected in the Module 1 demo.",
                    }
                ]
            ).to_csv(question_requirements, index=False)
        output = build_module1_features(
            dataframe,
            model_answer_column="scheme",
            student_answer_column="synthetic_answer",
            concept_reference_path=concept_reference,
            concept_source=concept_source,
            generated_concepts_path=generated_concepts,
            concept_generator_model_name=CONCEPT_GENERATOR_MODEL_NAME,
            concept_backend=concept_backend,
            concept_model_path=MODEL_PATH,
            concept_nli_model_name=NLI_MODEL_NAME,
            similarity_backend=similarity_backend,
            reasoning_backend=reasoning_backend,
            reasoning_model_path=MODEL_PATH,
            nli_model_name=NLI_MODEL_NAME,
            contradiction_backend=contradiction_backend,
            question_requirements_path=question_requirements,
            language_check_backend="simple",
            require_model_answer=True,
        )

    row = normalize_for_json(output.iloc[0].to_dict())
    return {
        "summary": build_result_summary(row),
        "concepts": {
            "present": split_concept_cell(row.get("concepts_present")),
            "partial": split_concept_cell(row.get("concepts_partial")),
            "missing": split_concept_cell(row.get("concepts_missing")),
            "details": parse_concept_details(row.get("concept_prediction_details")),
        },
        "raw": row,
    }


def build_result_summary(row: dict[str, object]) -> dict[str, object]:
    return {
        "processing_path": infer_processing_path(row),
        "concept_source": row.get("concept_source"),
        "concept_backend": row.get("concept_backend"),
        "similarity_backend": row.get("similarity_backend"),
        "concept_coverage_ratio": row.get("concept_coverage_ratio"),
        "semantic_similarity_score": row.get("semantic_similarity_score"),
        "reasoning_backend": row.get("reasoning_backend"),
        "reasoning_required": row.get("reasoning_required"),
        "reasoning_expected_type": row.get("reasoning_expected_type"),
        "reasoning_requirement_source": row.get("reasoning_requirement_source"),
        "reasoning_skip_reason": row.get("reasoning_skip_reason"),
        "reasoning_model_label": row.get("reasoning_model_label"),
        "reasoning_model_confidence": row.get("reasoning_model_confidence"),
        "reasoning_nli_label": row.get("reasoning_nli_label"),
        "reasoning_nli_entailment_score": row.get("reasoning_nli_entailment_score"),
        "reasoning_nli_neutral_score": row.get("reasoning_nli_neutral_score"),
        "reasoning_nli_contradiction_score": row.get("reasoning_nli_contradiction_score"),
        "reasoning_quality": row.get("reasoning_quality"),
        "reasoning_connective_count": row.get("reasoning_connective_count"),
        "contradiction_check_applied": row.get("contradiction_check_applied"),
        "contradiction_detected": row.get("contradiction_detected"),
        "contradiction_backend": row.get("contradiction_backend"),
        "contradiction_score": row.get("contradiction_score"),
        "contradiction_source_concept": row.get("contradiction_source_concept"),
        "language_quality_score": row.get("language_quality_score"),
        "spelling_error_count": row.get("spelling_error_count"),
        "grammar_error_count": row.get("grammar_error_count"),
        "cross_question_flag": row.get("cross_question_flag"),
        "answer_word_count": row.get("answer_word_count"),
    }


def infer_processing_path(row: dict[str, object]) -> str:
    if row.get("concept_backend") == "nli":
        return "nli"
    if row.get("concept_backend") == "trained-llm":
        return "llm"
    return "fallback"


def parse_concept_details(value: object) -> list[dict[str, object]]:
    details = []
    for part in split_concept_cell(value):
        if "=" not in part:
            continue
        concept_text, rest = part.rsplit("=", 1)
        pieces = rest.split(":")
        detail: dict[str, object] = {
            "concept": concept_text,
            "label": pieces[0] if pieces else "",
            "confidence": parse_float(pieces[1]) if len(pieces) > 1 else None,
        }
        if len(pieces) > 2 and "/" in pieces[2]:
            for score_part in pieces[2].split("/"):
                if len(score_part) < 2:
                    continue
                key = {
                    "E": "entailment",
                    "N": "neutral",
                    "C": "contradiction",
                }.get(score_part[0])
                if key:
                    detail[key] = parse_float(score_part[1:])
        details.append(detail)
    return details


def parse_float(value: object) -> float | None:
    try:
        return round(float(value), 4)
    except (TypeError, ValueError):
        return None


def split_concept_cell(value: object) -> list[str]:
    if value is None:
        return []
    text = str(value).strip()
    if not text:
        return []
    return [part.strip() for part in text.split("; ") if part.strip()]


def normalize_for_json(record: dict[str, object]) -> dict[str, object]:
    normalized: dict[str, object] = {}
    for key, value in record.items():
        if isinstance(value, list):
            normalized[key] = value
        elif isinstance(value, dict):
            normalized[key] = value
        elif pd.isna(value):
            normalized[key] = None
        elif hasattr(value, "item"):
            normalized[key] = value.item()
        else:
            normalized[key] = value
    return normalized


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Serve the Cleanstream Module 1 test page.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    server = ThreadingHTTPServer((args.host, args.port), Module1DemoHandler)
    print(f"Cleanstream Module 1 demo: http://{args.host}:{args.port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
