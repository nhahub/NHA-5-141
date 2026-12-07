
import sys
from pathlib import Path

import pandas as pd

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

import main as api  # noqa: E402


class FakeServices:
    def __init__(self, frame):
        self.questions = frame
        self.engine = object()
        self.threshold = 0.6508670808898135
        self.taxonomy = {}
        self.interventions = {}
        self.gemini_shadow_enabled = False

    @property
    def ready(self):
        return True


def test_question_selection_excludes_unseen_test_questions_and_avoids_repeats(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "DB_PATH", tmp_path / "sessions.sqlite3")
    api.init_db()

    frame = pd.DataFrame([
        {"question_id": "Q1", "concept_id": "GD_01", "question_text": "Training prompt 1", "question_split": "train"},
        {"question_id": "Q2", "concept_id": "GD_01", "question_text": "Training prompt 2", "question_split": "validation"},
        {"question_id": "Q3", "concept_id": "GD_01", "question_text": "Held-out prompt", "question_split": "test_unseen_question"},
    ])

    svc = FakeServices(frame)
    first = api.select_question(svc, "GD_01", "learner-test")

    with api.connect_db() as conn:
        conn.execute(
            "INSERT INTO sessions (session_id, learner_id, concept_id, question_id, question_text, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("S1", "learner-test", "GD_01", first["question_id"], first["question_text"], "2026-01-01", "2026-01-01"),
        )

    second = api.select_question(svc, "GD_01", "learner-test")

    assert first["question_id"] != second["question_id"]
    assert {first["question_id"], second["question_id"]} == {"Q1", "Q2"}


def test_public_question_never_exposes_reference_answers():
    row = pd.Series({
        "question_id": "Q1",
        "concept_id": "GD_01",
        "concept_name": "Gradient Descent",
        "question_text": "What is the learning rate?",
        "difficulty": "easy",
        "topic": "Optimization",
        "reference_answer": "SECRET ANSWER",
        "expected_key_points": "SECRET POINTS",
        "expected_misconceptions": "SECRET LABELS",
    })

    result = api.public_question(row)

    assert result["question_text"] == "What is the learning rate?"
    assert "reference_answer" not in result
    assert "expected_key_points" not in result
    assert "expected_misconceptions" not in result


def test_feedback_for_gate_abstention_is_english_and_has_no_diagnosis():
    svc = FakeServices(pd.DataFrame())
    svc.taxonomy = {}
    svc.interventions = {}

    prediction = {
        "pipeline_status": "abstained_by_diagnosis_gate",
        "correctness_label": "incorrect",
        "misconception_id": "",
        "misconception_candidate": "",
    }

    feedback = api.make_student_feedback(
        prediction,
        {"concept_id": "GD_01", "question_text": "Explain gradient descent."},
        svc,
    )

    assert feedback["diagnosis"] is None
    assert "مش" not in feedback["message"]
    assert feedback["follow_up_question"]


def test_local_api_database_is_created_under_artifacts(tmp_path, monkeypatch):
    monkeypatch.setattr(
        api,
        "DB_PATH",
        tmp_path / "artifacts" / "api_runtime" / "sessions.sqlite3",
    )

    api.init_db()

    assert api.DB_PATH.is_file()


def test_create_session_route_issues_question_from_backend_pool(tmp_path, monkeypatch):
    import asyncio
    import httpx

    monkeypatch.setattr(api, "DB_PATH", tmp_path / "sessions.sqlite3")
    api.init_db()

    frame = pd.DataFrame([
        {
            "question_id": "GD_Q1",
            "concept_id": "GD_01",
            "concept_name": "Gradient Descent",
            "question_text": "Explain update direction.",
            "difficulty": "easy",
            "topic": "Gradient",
            "question_split": "train",
        },
        {
            "question_id": "GD_Q2",
            "concept_id": "GD_01",
            "concept_name": "Gradient Descent",
            "question_text": "Explain update size.",
            "difficulty": "medium",
            "topic": "Learning rate",
            "question_split": "validation",
        },
        {
            "question_id": "GD_Q_TEST",
            "concept_id": "GD_01",
            "concept_name": "Gradient Descent",
            "question_text": "Held out.",
            "difficulty": "hard",
            "topic": "Test",
            "question_split": "test_unseen_question",
        },
    ])

    svc = FakeServices(frame)
    api.app.state.services = svc

    async def run():
        transport = httpx.ASGITransport(app=api.app)

        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://test",
        ) as client:
            response = await client.post(
                "/api/v1/sessions",
                json={"concept_id": "GD_01"},
            )

            assert response.status_code == 200, response.text

            body = response.json()

            assert body["question_id"] in {"GD_Q1", "GD_Q2"}
            assert body["question_text"]
            assert "reference_answer" not in body

            return body

    body = asyncio.run(run())

    assert body["status"] == "created"


def test_answer_pipeline_and_followup_route_keep_review_pending(tmp_path, monkeypatch):
    import asyncio
    import httpx

    monkeypatch.setattr(api, "DB_PATH", tmp_path / "sessions.sqlite3")
    api.init_db()

    frame = pd.DataFrame([
        {
            "question_id": "GD_Q1",
            "concept_id": "GD_01",
            "concept_name": "Gradient Descent",
            "question_text": "Explain update direction.",
            "difficulty": "easy",
            "topic": "Gradient",
            "question_split": "train",
        },
    ])

    class DummyEngine:
        threshold = 0.9675421887000231

        def predict_one(self, **kwargs):
            return {
                "response_id": kwargs.get("response_id", ""),
                "question_id": kwargs["question_id"],
                "concept_id": kwargs["concept_id"],
                "correctness_label": "incorrect",
                "diagnosis_gate_threshold": self.threshold,
                "diagnosis_gate_decision": "unclassified_error",
                "misconception_candidate": "",
                "misconception_model_probability": None,
                "misconception_top2": "",
                "misconception_id": "",
                "pipeline_status": "abstained_by_diagnosis_gate",
                "decision_trace": "test",
            }

    svc = FakeServices(frame)
    svc.engine = DummyEngine()
    svc.positive_label = "diagnosed_single"
    svc.abstain_label = "unclassified_error"

    def fake_open_set(predictions, engine, input_frame, threshold):
        out = predictions.copy()
        out["pipeline_status"] = "abstained_by_diagnosis_gate"
        out["diagnosis_gate_decision"] = "unclassified_error"
        out["misconception_confidence_decision"] = "not_run"
        out["diagnosis_gate_threshold"] = engine.threshold
        return out

    monkeypatch.setattr(
        api.feedback_core,
        "apply_open_set_policy",
        fake_open_set,
    )

    api.app.state.services = svc

    async def run():
        transport = httpx.ASGITransport(app=api.app)

        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://test",
        ) as client:
            created = await client.post(
                "/api/v1/sessions",
                json={"concept_id": "GD_01"},
            )

            assert created.status_code == 200, created.text

            sid = created.json()["session_id"]

            answered = await client.post(
                f"/api/v1/sessions/{sid}/answers",
                json={
                    "answer_text": (
                        "I think the learning rate controls "
                        "the gradient direction."
                    )
                },
            )

            assert answered.status_code == 200, answered.text

            answer_body = answered.json()

            assert answer_body["evaluated"] is True
            assert answer_body["feedback"]["diagnosis"] is None
            assert answer_body["mastery_status"] == "not_established"

            follow = await client.post(
                f"/api/v1/sessions/{sid}/follow-up",
                json={
                    "follow_up_answer": (
                        "The gradient determines direction; "
                        "the learning rate sets the step size."
                    )
                },
            )

            assert follow.status_code == 200, follow.text

            follow_body = follow.json()

            assert follow_body["status"] == "received_pending_review"
            assert follow_body["evaluated"] is False
            assert follow_body["mastery_status"] == "not_established"

    asyncio.run(run())

