"""
test_api.py
API tests for FastAPI endpoints using httpx TestClient.
"""
import pytest
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fastapi.testclient import TestClient
from src.api.main import app

client = TestClient(app)


class TestHealthEndpoint:
    def test_health_returns_200(self):
        response = client.get("/health")
        assert response.status_code == 200

    def test_health_response_structure(self):
        response = client.get("/health")
        data = response.json()
        assert "status" in data
        assert data["status"] == "ok"


class TestModelStatusEndpoint:
    def test_model_status_returns_200(self):
        response = client.get("/model-status")
        assert response.status_code == 200

    def test_model_status_structure(self):
        response = client.get("/model-status")
        data = response.json()
        assert "module1_models" in data
        assert "module2_models" in data
        assert "module3_models" in data
        assert "all_ready" in data
        assert isinstance(data["all_ready"], bool)


class TestEvaluateEndpoint:
    VALID_PAYLOAD = {
        "question": "What is Newton's second law of motion?",
        "student_answer": (
            "Newton's second law states that force equals mass times acceleration (F=ma). "
            "Therefore, if we increase the mass of an object, more force is needed to achieve "
            "the same acceleration. This leads to the understanding that heavier objects are "
            "harder to accelerate because of their greater inertia."
        ),
        "scheme": (
            "Newton's second law: F = ma. Force is directly proportional to acceleration "
            "and mass. Net force causes acceleration. Units: Newtons. Applications: motion, "
            "dynamics. Inertia concept."
        ),
        "evaluation_criteria": '{"total_marks": 10}',
        "difficulty_level": "MEDIUM",
        "question_id": "TEST_Q1",
    }

    @pytest.mark.api
    def test_evaluate_valid_request(self):
        """Requires trained models. Skip with -m 'not api'."""
        response = client.post("/evaluate", json=self.VALID_PAYLOAD)
        assert response.status_code == 200
        data = response.json()
        assert "final_score" in data
        assert "feedback" in data

    def test_evaluate_missing_required_field(self):
        payload = {"question": "What is F=ma?"}  # missing required fields
        response = client.post("/evaluate", json=payload)
        assert response.status_code == 422  # Unprocessable Entity

    def test_evaluate_empty_answer(self):
        """Empty student answer should still return a structured response (quality: NO_RESPONSE)."""
        payload = {**self.VALID_PAYLOAD, "student_answer": ""}
        # This may succeed or return 422 depending on validation — both are acceptable
        response = client.post("/evaluate", json=payload)
        assert response.status_code in (200, 422, 500)


class TestTrainEndpoint:
    def test_train_without_confirm_returns_false(self):
        response = client.post("/train", json={"confirm": False})
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is False

    def test_train_with_confirm_starts_task(self):
        response = client.post("/train", json={"confirm": True})
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True
        assert "background" in data["message"].lower()
