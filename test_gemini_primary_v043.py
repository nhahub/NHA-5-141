
import asyncio
import importlib.util
import sys
import threading
from pathlib import Path

import pandas as pd
import pytest
import httpx

PROJECT_ROOT = Path(__file__).resolve().parent
BACKEND_DIR = PROJECT_ROOT / "backend"
sys.path.insert(0, str(PROJECT_ROOT))
spec = importlib.util.spec_from_file_location(
    "gemini_primary_api_test",
    BACKEND_DIR / "main_gemini_primary_v043_candidate.py",
)
api = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = api
spec.loader.exec_module(api)


class FakeGemini:
    enabled = True
    def __init__(self, answer=None, follow=None):
        self.answer = answer or {
            "available": True, "status": "completed", "correctness": "partially_correct",
            "feedback": "You identified the update step; clarify its relation to the gradient.",
            "follow_up_question": "What determines the update direction and what determines its size?",
            "key_points": [], "key_points_coverage": 0.5,
            "misconception_candidates": [], "evidence": [],
            "diagnosis_validation_status": "no_candidate",
        }
        self.follow = follow or {
            "available": True, "status": "completed", "assessment_source": "gemini",
            "correctness": "correct", "understanding_change": "improved",
            "resolved_misconception_ids": [], "remaining_misconception_ids": [],
            "evidence_quote": "the gradient determines direction",
            "reasoning": "The response now distinguishes direction from step size.",
            "feedback": "Good clarification.", "confidence": 0.8,
            "mastery_status": "not_established", "review_status": "pending_human_review",
        }
        self.analyze_calls = 0
        self.follow_calls = 0
    def analyze(self, **kwargs):
        self.analyze_calls += 1
        return self.answer
    def assess_follow_up(self, **kwargs):
        self.follow_calls += 1
        return self.follow


class FakeServices:
    def __init__(self, gemini):
        self.questions = pd.DataFrame([{
            "question_id": "GD_Q1", "concept_id": "GD_01",
            "concept_name": "Gradient Descent",
            "question_text": "Explain how gradient descent updates model parameters.",
            "difficulty": "easy", "topic": "Gradient Descent",
            "question_type": "conceptual", "question_split": "train",
            "expected_key_points": '["gradient gives update direction", "learning rate controls step size"]',
            "possible_misconception_ids": '["GD_M01"]',
            "reference_answer": "private rubric",
        }])
        self.gemini = gemini
        self.gemini_shadow_enabled = True
        self.taxonomy = {"GD_M01": {"concept_id": "GD_01", "short_name": "Direction confusion"}}
        self.evidence_contracts = {"contracts": []}
        self.engine = None
        self.threshold = None
    @property
    def ready(self):
        return True


def setup_api(tmp_path, gemini):
    api.DB_PATH = tmp_path / "sessions.sqlite3"
    api.init_db()
    svc = FakeServices(gemini)
    api.app.state.services = svc
    return svc


def run(coro):
    return asyncio.run(coro)


def test_gemini_is_primary_and_local_model_is_not_called(tmp_path):
    gemini = FakeGemini()
    svc = setup_api(tmp_path, gemini)
    async def scenario():
        transport = httpx.ASGITransport(app=api.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            created = await client.post("/api/v1/sessions", json={"concept_id": "GD_01"})
            assert created.status_code == 200
            sid = created.json()["session_id"]
            response = await client.post(f"/api/v1/sessions/{sid}/answers", json={"answer_text": "The gradient determines direction while learning rate controls step size."})
            assert response.status_code == 200, response.text
            body = response.json()
            assert body["prediction"]["assessment_source"] == "gemini"
            assert body["feedback"]["follow_up_question"]
            assert body["mastery_status"] == "not_established"
            assert gemini.analyze_calls == 1
            assert svc.engine is None
    run(scenario())


def test_gemini_unavailable_returns_503_and_retains_answer_for_retry(tmp_path):
    gemini = FakeGemini(answer={"available": False, "status": "api_error", "execution_http_status": 503, "execution_retryability": "likely_retryable"})
    setup_api(tmp_path, gemini)
    async def scenario():
        transport = httpx.ASGITransport(app=api.app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            created = await client.post("/api/v1/sessions", json={"concept_id": "GD_01"})
            sid = created.json()["session_id"]
            response = await client.post(f"/api/v1/sessions/{sid}/answers", json={"answer_text": "The learning rate controls the step size."})
            assert response.status_code == 503
            with api.db_connection() as conn:
                row = conn.execute("SELECT status, student_answer FROM sessions WHERE session_id = ?", (sid,)).fetchone()
            assert row["status"] == "awaiting_answer"
            assert row["student_answer"] == "The learning rate controls the step size."
    run(scenario())


def test_follow_up_is_sent_to_gemini_and_saved_as_semantic_assessment(tmp_path):
    gemini = FakeGemini()
    setup_api(tmp_path, gemini)
    async def scenario():
        transport = httpx.ASGITransport(app=api.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            created = await client.post("/api/v1/sessions", json={"concept_id": "GD_01"})
            sid = created.json()["session_id"]
            first = await client.post(f"/api/v1/sessions/{sid}/answers", json={"answer_text": "The gradient determines the direction and learning rate determines step size."})
            assert first.status_code == 200
            follow = await client.post(f"/api/v1/sessions/{sid}/follow-up", json={"follow_up_answer": "The gradient determines direction, and learning rate sets step size."})
            assert follow.status_code == 200, follow.text
            body = follow.json()
            assert body["assessment_method"] == "gemini_semantic"
            assert body["assessment"]["understanding_change"] == "improved"
            assert body["mastery_status"] == "not_established"
            assert gemini.follow_calls == 1
    run(scenario())


def test_follow_up_provider_failure_does_not_mark_response_complete(tmp_path):
    gemini = FakeGemini(follow={"available": False, "status": "service_unavailable", "execution_http_status": 503, "execution_retryability": "likely_retryable"})
    setup_api(tmp_path, gemini)
    async def scenario():
        transport = httpx.ASGITransport(app=api.app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            created = await client.post("/api/v1/sessions", json={"concept_id": "GD_01"})
            sid = created.json()["session_id"]
            first = await client.post(f"/api/v1/sessions/{sid}/answers", json={"answer_text": "The gradient determines direction and learning rate sets step size."})
            assert first.status_code == 200
            follow = await client.post(f"/api/v1/sessions/{sid}/follow-up", json={"follow_up_answer": "The gradient determines direction."})
            assert follow.status_code == 503
            with api.db_connection() as conn:
                row = conn.execute("SELECT follow_up_status, follow_up_answer FROM sessions WHERE session_id = ?", (sid,)).fetchone()
            assert row["follow_up_status"] == "awaiting_response"
            assert row["follow_up_answer"] == "The gradient determines direction."
    run(scenario())


def test_different_answer_cannot_replace_saved_answer_after_provider_failure(tmp_path):
    gemini = FakeGemini(answer={
        "available": False, "status": "api_error",
        "execution_http_status": 503,
    })
    setup_api(tmp_path, gemini)

    async def scenario():
        transport = httpx.ASGITransport(app=api.app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            created = await client.post("/api/v1/sessions", json={"concept_id": "GD_01"})
            sid = created.json()["session_id"]

            first = await client.post(
                f"/api/v1/sessions/{sid}/answers",
                json={"answer_text": "Original saved answer"},
            )
            assert first.status_code == 503

            second = await client.post(
                f"/api/v1/sessions/{sid}/answers",
                json={"answer_text": "Different replacement answer"},
            )
            assert second.status_code == 409

            with api.db_connection() as conn:
                row = conn.execute(
                    "SELECT student_answer, status FROM sessions WHERE session_id = ?",
                    (sid,),
                ).fetchone()

            assert row["student_answer"] == "Original saved answer"
            assert row["status"] == "awaiting_answer"
            assert gemini.analyze_calls == 1

    run(scenario())


def test_concurrent_duplicate_answer_is_rejected(tmp_path):
    entered = threading.Event()
    release = threading.Event()

    class BlockingGemini(FakeGemini):
        def analyze(self, **kwargs):
            self.analyze_calls += 1
            entered.set()
            if not release.wait(timeout=10):
                raise TimeoutError("Test synchronization timed out.")
            return self.answer

    gemini = BlockingGemini()
    setup_api(tmp_path, gemini)

    async def scenario():
        transport = httpx.ASGITransport(app=api.app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            created = await client.post("/api/v1/sessions", json={"concept_id": "GD_01"})
            sid = created.json()["session_id"]
            url = f"/api/v1/sessions/{sid}/answers"
            payload = {"answer_text": "The gradient determines direction."}

            first_task = asyncio.create_task(client.post(url, json=payload))
            try:
                entered_ok = await asyncio.to_thread(entered.wait, 5)
                assert entered_ok, "First request did not reach FakeGemini."

                second = await client.post(url, json=payload)
                assert second.status_code == 409
            finally:
                release.set()

            first = await first_task
            assert first.status_code == 200, first.text
            assert gemini.analyze_calls == 1

    run(scenario())


def test_other_learner_session_is_not_accessible(tmp_path):
    gemini = FakeGemini()
    setup_api(tmp_path, gemini)

    async def scenario():
        transport = httpx.ASGITransport(app=api.app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            created = await client.post("/api/v1/sessions", json={"concept_id": "GD_01"})
            sid = created.json()["session_id"]

            with api.db_connection() as conn:
                conn.execute(
                    "UPDATE sessions SET learner_id = ? WHERE session_id = ?",
                    ("another-learner", sid),
                )

            answer = await client.post(
                f"/api/v1/sessions/{sid}/answers",
                json={"answer_text": "Attempt to access another learner"},
            )
            follow = await client.post(
                f"/api/v1/sessions/{sid}/follow-up",
                json={"follow_up_answer": "Attempt to access another learner"},
            )
            history = await client.get("/api/v1/history")
            progress = await client.get("/api/v1/progress")

            assert answer.status_code == 404
            assert follow.status_code == 404
            assert history.status_code == 200
            assert history.json()["sessions"] == []
            assert progress.status_code == 200
            assert progress.json()["concepts"] == []
            assert gemini.analyze_calls == 0
            assert gemini.follow_calls == 0

    run(scenario())


def test_startup_recovery_resets_only_interrupted_local_evaluations(tmp_path):
    setup_api(tmp_path, FakeGemini())

    with api.db_connection() as conn:
        for sid, status, follow_status, answer, follow_answer in [
            ("stuck-answer", "evaluating_answer", "not_requested", "Saved answer", ""),
            ("stuck-follow", "answer_evaluated", "evaluating", "Initial answer", ""),
            ("completed", "answer_evaluated", "completed_gemini", "Finished answer", "Finished follow-up"),
        ]:
            conn.execute(
                """INSERT INTO sessions (
                    session_id, learner_id, concept_id, question_id, question_text,
                    status, student_answer, follow_up_answer, follow_up_status,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    sid, api.LOCAL_LEARNER_ID, "GD_01", "GD_Q1", "Test question",
                    status, answer, follow_answer, follow_status,
                    api.now_iso(), api.now_iso(),
                ),
            )

    recovered = api.recover_interrupted_evaluations()

    assert recovered == {"answers_recovered": 1, "follow_ups_recovered": 1}

    with api.db_connection() as conn:
        rows = {
            row["session_id"]: row
            for row in conn.execute(
                "SELECT * FROM sessions"
            ).fetchall()
        }

    assert rows["stuck-answer"]["status"] == "awaiting_answer"
    assert rows["stuck-answer"]["student_answer"] == "Saved answer"
    assert rows["stuck-follow"]["follow_up_status"] == "awaiting_response"
    assert rows["stuck-follow"]["follow_up_answer"] == ""
    assert rows["completed"]["status"] == "answer_evaluated"
    assert rows["completed"]["follow_up_status"] == "completed_gemini"


def test_startup_recovery_does_not_touch_other_learner_sessions(tmp_path):
    setup_api(tmp_path, FakeGemini())

    with api.db_connection() as conn:
        conn.execute(
            """INSERT INTO sessions (
                session_id, learner_id, concept_id, question_id, question_text,
                status, student_answer, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                "other-user-stuck", "another-learner", "GD_01", "GD_Q1",
                "Test question", "evaluating_answer", "Their answer",
                api.now_iso(), api.now_iso(),
            ),
        )

    recovered = api.recover_interrupted_evaluations()
    assert recovered == {"answers_recovered": 0, "follow_ups_recovered": 0}

    with api.db_connection() as conn:
        row = conn.execute(
            "SELECT status FROM sessions WHERE session_id = ?",
            ("other-user-stuck",),
        ).fetchone()

    assert row["status"] == "evaluating_answer"



def test_question_selection_fails_closed_without_safe_split_metadata(tmp_path):
    svc = FakeServices(FakeGemini())
    svc.questions = svc.questions.drop(columns=["question_split"])
    setup_api(tmp_path, FakeGemini())
    with pytest.raises(api.HTTPException) as exc:
        api.select_question(svc, "GD_01", api.LOCAL_LEARNER_ID)
    assert exc.value.status_code == 503


def test_question_selection_never_falls_back_to_test_questions(tmp_path):
    svc = FakeServices(FakeGemini())
    svc.questions.loc[:, "question_split"] = " test_unseen_questions "
    setup_api(tmp_path, FakeGemini())
    with pytest.raises(api.HTTPException) as exc:
        api.select_question(svc, "GD_01", api.LOCAL_LEARNER_ID)
    assert exc.value.status_code == 503


def test_invalid_supported_misconception_is_rejected_and_session_recovered(tmp_path):
    gemini = FakeGemini(answer={
        "available": True, "status": "completed", "correctness": "incorrect",
        "feedback": "Review the concept.", "follow_up_question": "Explain why.",
        "misconception_candidates": [{
            "misconception_id": "NOT_IN_TAXONOMY",
            "semantic_validation": "supported_pending_sme_review",
        }],
        "key_points": [], "evidence": [],
    })
    setup_api(tmp_path, gemini)
    async def scenario():
        transport = httpx.ASGITransport(app=api.app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            created = await client.post("/api/v1/sessions", json={"concept_id": "GD_01"})
            sid = created.json()["session_id"]
            response = await client.post(f"/api/v1/sessions/{sid}/answers", json={"answer_text": "This answer is sufficiently long."})
            assert response.status_code == 502
            with api.db_connection() as conn:
                row = conn.execute("SELECT status, student_answer FROM sessions WHERE session_id = ?", (sid,)).fetchone()
            assert row["status"] == "awaiting_answer"
            assert row["student_answer"] == "This answer is sufficiently long."
    run(scenario())


def test_answer_postprocessing_failure_resets_evaluation_state(tmp_path):
    gemini = FakeGemini(answer={
        "available": True, "status": "completed", "correctness": "correct",
        "feedback": "Good.", "follow_up_question": "Why?", "key_points": [],
        "evidence": [], "misconception_candidates": [], "key_points_coverage": float("nan"),
    })
    setup_api(tmp_path, gemini)
    async def scenario():
        transport = httpx.ASGITransport(app=api.app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            created = await client.post("/api/v1/sessions", json={"concept_id": "GD_01"})
            sid = created.json()["session_id"]
            response = await client.post(f"/api/v1/sessions/{sid}/answers", json={"answer_text": "This answer is sufficiently long."})
            assert response.status_code == 502
            with api.db_connection() as conn:
                row = conn.execute("SELECT status FROM sessions WHERE session_id = ?", (sid,)).fetchone()
            assert row["status"] == "awaiting_answer"
    run(scenario())


def test_follow_up_answer_is_retained_and_must_match_on_retry(tmp_path):
    gemini = FakeGemini(follow={"available": False, "status": "api_error"})
    setup_api(tmp_path, gemini)
    async def scenario():
        transport = httpx.ASGITransport(app=api.app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            created = await client.post("/api/v1/sessions", json={"concept_id": "GD_01"})
            sid = created.json()["session_id"]
            first = await client.post(f"/api/v1/sessions/{sid}/answers", json={"answer_text": "The gradient determines direction and learning rate sets step size."})
            assert first.status_code == 200
            response_text = "The gradient determines direction."
            failed = await client.post(f"/api/v1/sessions/{sid}/follow-up", json={"follow_up_answer": response_text})
            assert failed.status_code == 503
            different = await client.post(f"/api/v1/sessions/{sid}/follow-up", json={"follow_up_answer": "A different follow-up answer."})
            assert different.status_code == 409
            with api.db_connection() as conn:
                row = conn.execute("SELECT follow_up_status, follow_up_answer FROM sessions WHERE session_id = ?", (sid,)).fetchone()
            assert row["follow_up_status"] == "awaiting_response"
            assert row["follow_up_answer"] == response_text
    run(scenario())


def test_session_ids_use_full_uuid_entropy(tmp_path):
    setup_api(tmp_path, FakeGemini())
    async def scenario():
        transport = httpx.ASGITransport(app=api.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            created = await client.post("/api/v1/sessions", json={"concept_id": "GD_01"})
            sid = created.json()["session_id"]
            assert sid.startswith("AT-")
            assert len(sid.removeprefix("AT-")) == 32
    run(scenario())



def test_startup_recovery_preserves_saved_follow_up_answer(tmp_path):
    setup_api(tmp_path, FakeGemini())
    saved = "The gradient determines direction."
    with api.db_connection() as conn:
        conn.execute(
            """INSERT INTO sessions (
                session_id, learner_id, concept_id, question_id, question_text,
                status, student_answer, follow_up_answer, follow_up_status,
                created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                "stuck-follow-saved", api.LOCAL_LEARNER_ID, "GD_01", "GD_Q1",
                "Test question", "answer_evaluated", "Initial answer", saved,
                "evaluating", api.now_iso(), api.now_iso(),
            ),
        )
    recovered = api.recover_interrupted_evaluations()
    assert recovered["follow_ups_recovered"] == 1
    with api.db_connection() as conn:
        row = conn.execute(
            "SELECT follow_up_status, follow_up_answer FROM sessions WHERE session_id = ?",
            ("stuck-follow-saved",),
        ).fetchone()
    assert row["follow_up_status"] == "awaiting_response"
    assert row["follow_up_answer"] == saved


def test_supported_misconception_from_wrong_concept_is_rejected(tmp_path):
    gemini = FakeGemini(answer={
        "available": True, "status": "completed", "correctness": "incorrect",
        "feedback": "Review the concept.", "follow_up_question": "Explain why.",
        "misconception_candidates": [{
            "misconception_id": "GD_M01",
            "semantic_validation": "supported_pending_sme_review",
        }],
        "key_points": [], "evidence": [],
    })
    svc = setup_api(tmp_path, gemini)
    svc.taxonomy["GD_M01"]["concept_id"] = "OG_01"
    async def scenario():
        transport = httpx.ASGITransport(app=api.app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            created = await client.post("/api/v1/sessions", json={"concept_id": "GD_01"})
            sid = created.json()["session_id"]
            response = await client.post(f"/api/v1/sessions/{sid}/answers", json={"answer_text": "This answer is sufficiently long."})
            assert response.status_code == 502
            with api.db_connection() as conn:
                row = conn.execute("SELECT status FROM sessions WHERE session_id = ?", (sid,)).fetchone()
            assert row["status"] == "awaiting_answer"
    run(scenario())
