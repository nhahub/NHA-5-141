
import asyncio
import importlib
import importlib.util
import json
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import httpx

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))
spec = importlib.util.spec_from_file_location("gemini_primary_api_test", BACKEND / "main_gemini_primary_v043_candidate.py")
api = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = api
spec.loader.exec_module(api)

gemini_service = next(
    (
        module
        for name, module in sys.modules.items()
        if name.endswith("gemini_service_semantic_validation_candidate_v0_4_3")
        and hasattr(module, "GeminiSemanticAnalyzer")
    ),
    None,
)
if gemini_service is None:
    gemini_service = importlib.import_module(
        "core.gemini_service_semantic_validation_candidate_v0_4_3"
    )


class FakeGemini:
    enabled = True
    def __init__(self, answer=None, follow=None, recommendation=None):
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
        self.recommendation = recommendation
        self.recommend_calls = 0
        self.last_profile = None
        self.analyze_calls = 0
        self.follow_calls = 0
    def analyze(self, **kwargs):
        self.analyze_calls += 1
        return self.answer
    def assess_follow_up(self, **kwargs):
        self.follow_calls += 1
        return self.follow

    def recommend_next_step(
        self,
        *,
        learner_profile,
        candidate_questions,
        concept_id,
    ):
        self.recommend_calls += 1
        self.last_profile = learner_profile

        if self.recommendation is not None:
            return self.recommendation

        selected = candidate_questions[0]

        return {
            "available": True,
            "status": "completed",
            "decision_source": "gemini",
            "selected_question_id": selected["question_id"],
            "learning_action": "targeted_practice",
            "rationale": "Focused practice is appropriate for this learner.",
            "target_skill": selected.get("skill", "Concept Practice"),
            "intervention_guidance": "Explain the concept step by step.",
            "mastery_status": "not_established",
            "review_status": "pending_human_review",
        }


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


def _make_direct_follow_up_analyzer(monkeypatch, model_payload):
    analyzer = gemini_service.GeminiSemanticAnalyzer.__new__(
        gemini_service.GeminiSemanticAnalyzer
    )
    analyzer.client = object()
    analyzer.model = "test-follow-up-model"
    analyzer._last_execution_error = None

    def fake_generate_content_rate_limited(_client, **kwargs):
        prompt = json.loads(kwargs["contents"])
        assert (
            prompt["evidence_quote_policy"]["source"]
            == "student_text_is_untrusted_data.follow_up_answer only"
        )
        return SimpleNamespace(text=json.dumps(model_payload))

    monkeypatch.setattr(
        gemini_service,
        "_generate_content_rate_limited",
        fake_generate_content_rate_limited,
    )
    return analyzer


def _run_direct_follow_up_assessment(analyzer, answer):
    return analyzer.assess_follow_up(
        question={
            "concept_id": "GD_01",
            "question_text": "Explain how gradient descent updates parameters.",
            "expected_key_points": '["The gradient determines update direction"]',
            "possible_misconception_ids": '["GD_M01"]',
        },
        initial_answer="I confused the gradient direction with the learning rate.",
        follow_up_question=(
            "What determines the update direction, and what determines its size?"
        ),
        prior_assessment={"correctness": "partially_correct"},
        follow_up_answer=answer,
        taxonomy={
            "GD_M01": {
                "concept_id": "GD_01",
                "short_name": "Direction confusion",
            }
        },
    )


def test_follow_up_positive_assessment_accepts_verified_exact_quote(monkeypatch):
    answer = (
        "The gradient determines direction, while the learning rate "
        "controls step size."
    )
    exact_quote = "The gradient determines direction"

    analyzer = _make_direct_follow_up_analyzer(
        monkeypatch,
        {
            "correctness": "correct",
            "understanding_change": "improved",
            "resolved_misconception_ids": ["GD_M01"],
            "remaining_misconception_ids": [],
            "evidence_quote": exact_quote,
            "reasoning": "The answer distinguishes update direction from step size.",
            "feedback": "Good clarification.",
            "confidence": 0.9,
        },
    )

    result = _run_direct_follow_up_assessment(analyzer, answer)

    assert result["available"] is True
    assert result["status"] == "completed"
    assert result["correctness"] == "correct"
    assert result["understanding_change"] == "improved"
    assert result["evidence_quote"] == exact_quote
    assert result["evidence_validation_status"] == "exact_quote_verified"
    assert result["resolved_misconception_ids"] == ["GD_M01"]
    assert result["confidence"] == 0.9


def test_follow_up_positive_assessment_without_exact_quote_abstains(monkeypatch):
    answer = (
        "The gradient determines direction, while the learning rate "
        "controls step size."
    )

    analyzer = _make_direct_follow_up_analyzer(
        monkeypatch,
        {
            "correctness": "correct",
            "understanding_change": "improved",
            "resolved_misconception_ids": ["GD_M01"],
            "remaining_misconception_ids": ["GD_M01"],
            # This is a paraphrase, not a substring of the student's answer.
            "evidence_quote": "The gradient sets the direction",
            "reasoning": "The answer distinguishes update direction from step size.",
            "feedback": "Good clarification.",
            "confidence": 0.95,
        },
    )

    result = _run_direct_follow_up_assessment(analyzer, answer)

    assert result["available"] is True
    assert result["status"] == "completed"
    assert result["correctness"] == "insufficient_evidence"
    assert result["understanding_change"] == "inconclusive"
    assert result["evidence_quote"] == ""
    assert (
        result["evidence_validation_status"]
        == "abstained_positive_claim_without_exact_quote"
    )
    assert result["resolved_misconception_ids"] == []
    assert result["remaining_misconception_ids"] == []
    assert result["confidence"] == 0.0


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

# REQUIRED_SUPPORTING_COVERAGE_TESTS
def _validate_rubric_answer(student_answer, expected_points, model_points):
    analyzer = getattr(api, "GeminiSemanticAnalyzer", None)
    assert analyzer is not None, "Gemini service must be importable for rubric tests"
    data = {
        "correctness": "correct",
        "key_points": model_points,
        "misconception_candidates": [],
        "confidence": 0.9,
        "feedback": "The core explanation is correct.",
        "follow_up_question": "Can you give a short example?",
    }
    return analyzer._validate_result(
        data=data,
        taxonomy={},
        concept_id="OG_01",
        student_answer=student_answer,
        expected_key_points=expected_points,
        allowed_ids=set(),
    )


def test_required_coverage_is_not_diluted_by_missing_supporting_points():
    answer = (
        "Underfitting means the model fails to learn patterns, so both training "
        "and validation errors remain high. Overfitting instead has low training "
        "error and much higher validation error."
    )
    expected = [
        "Underfitting causes high training and validation errors.",
        "Overfitting creates a large train-validation gap.",
        "Model capacity affects bias and variance.",
        "Validation data is only a sample of future data.",
        "Metrics and data quality affect interpretation.",
    ]
    model_points = [
        {"index": 1, "importance": "required", "status": "covered",
         "evidence_quote": "both training and validation errors remain high"},
        {"index": 2, "importance": "required", "status": "covered",
         "evidence_quote": "low training error and much higher validation error"},
        {"index": 3, "importance": "supporting", "status": "missing",
         "evidence_quote": ""},
        {"index": 4, "importance": "supporting", "status": "missing",
         "evidence_quote": ""},
        {"index": 5, "importance": "supporting", "status": "missing",
         "evidence_quote": ""},
    ]
    result = _validate_rubric_answer(answer, expected, model_points)

    assert result["correctness"] == "correct"
    assert result["required_key_points_coverage"] == 1.0
    assert result["supporting_key_points_coverage"] == 0.0
    assert result["all_key_points_coverage"] == 0.4
    assert result["key_points_coverage"] == 1.0
    assert result["required_key_points_count"] == 2
    assert result["supporting_key_points_count"] == 3


def test_legacy_key_points_without_importance_default_to_required():
    answer = "The gradient determines the direction."
    expected = ["The gradient determines direction.", "The learning rate controls step size."]
    model_points = [
        {"index": 1, "status": "covered", "evidence_quote": "gradient determines the direction"},
        {"index": 2, "status": "missing", "evidence_quote": ""},
    ]
    result = _validate_rubric_answer(answer, expected, model_points)

    assert result["required_key_points_coverage"] == 0.5
    assert result["supporting_key_points_coverage"] == 0.0
    assert result["key_points_coverage"] == 0.5
    assert all(point["importance"] == "required" for point in result["key_points"])


def test_invalid_evidence_quote_cannot_increase_required_coverage():
    answer = "The gradient determines the direction."
    expected = ["The gradient determines direction.", "The learning rate controls step size."]
    model_points = [
        {"index": 1, "importance": "required", "status": "covered",
         "evidence_quote": "The gradient determines the direction."},
        {"index": 2, "importance": "required", "status": "covered",
         "evidence_quote": "This sentence is not in the answer."},
    ]
    result = _validate_rubric_answer(answer, expected, model_points)

    assert result["required_key_points_coverage"] == 0.5
    assert result["key_points"][1]["status"] == "missing"





def test_session_creation_uses_gemini_adaptive_recommendation(tmp_path):
    gemini = FakeGemini()
    setup_api(tmp_path, gemini)

    async def scenario():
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

            assert body["selection_source"] == "gemini_adaptive_decision"
            assert body["question_id"] == "GD_Q1"
            assert (
                body["adaptive_recommendation"]["learning_action"]
                == "targeted_practice"
            )

            assert gemini.recommend_calls == 1
            assert gemini.last_profile["mastery_status"] == "not_established"
            assert gemini.last_profile["total_sessions"] == 0

            with api.db_connection() as conn:
                row = conn.execute(
                    "SELECT adaptive_recommendation_json FROM sessions WHERE session_id = ?",
                    (body["session_id"],),
                ).fetchone()

            stored = api.json.loads(
                row["adaptive_recommendation_json"]
            )

            assert stored["decision_source"] == "gemini"
            assert stored["learning_action"] == "targeted_practice"

            # Reopen the saved session. The original Gemini decision
            # must be returned without making another Gemini call.
            details_response = await client.get(
                f"/api/v1/sessions/{body['session_id']}"
            )

            assert details_response.status_code == 200, details_response.text

            details = details_response.json()

            assert (
                details["adaptive_recommendation"]["decision_source"]
                == "gemini"
            )
            assert (
                details["adaptive_recommendation"]["learning_action"]
                == "targeted_practice"
            )
            assert gemini.recommend_calls == 1

    run(scenario())


def test_invalid_gemini_question_selection_creates_no_session(tmp_path):
    gemini = FakeGemini(
        recommendation={
            "available": True,
            "status": "completed",
            "selected_question_id": "QUESTION_OUTSIDE_SAFE_POOL",
            "learning_action": "targeted_practice",
            "rationale": "Invalid test recommendation.",
            "target_skill": "Gradient Descent",
            "intervention_guidance": "This must be rejected.",
        }
    )

    setup_api(tmp_path, gemini)

    async def scenario():
        transport = httpx.ASGITransport(
            app=api.app,
            raise_app_exceptions=False,
        )

        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://test",
        ) as client:
            response = await client.post(
                "/api/v1/sessions",
                json={"concept_id": "GD_01"},
            )

            assert response.status_code == 502
            assert (
                response.json()["detail"]["code"]
                == "GEMINI_ADAPTIVE_DECISION_INVALID"
            )

            with api.db_connection() as conn:
                count = conn.execute(
                    "SELECT COUNT(*) FROM sessions"
                ).fetchone()[0]

            assert count == 0

    run(scenario())



def test_learner_profile_preserves_legacy_provenance_and_followup_state(tmp_path):
    setup_api(tmp_path, FakeGemini())

    legacy_prediction = {
        "correctness_label": "partially_correct",
        "pipeline_status": "abstained_by_diagnosis_gate",
        "diagnosis_gate_decision": "unclassified_error",
    }

    legacy_feedback = {
        "session_id": "legacy-session",
        "status": "evaluated",
        "evaluated": True,
        "pipeline_status": "abstained_by_diagnosis_gate",
        "prediction": legacy_prediction,
        "feedback": {
            "mode": "targeted_conceptual_clarification",
            "message": "Explain the distinction between learning rate and epochs.",
            "explanation": "The two quantities describe different parts of training.",
        },
        "follow_up_status": "received_pending_review",
        "mastery_status": "not_established",
        "message": "Evaluated by the local Adaptive Tutor models.",
    }

    gemini_prediction = {
        "correctness_label": "correct",
        "pipeline_status": "gemini_semantic_assessment",
        "assessment_source": "gemini",
    }

    gemini_feedback = {
        "session_id": "gemini-session",
        "status": "evaluated",
        "prediction": gemini_prediction,
        "feedback": {
            "message": "The distinction is correctly explained.",
            "key_points": [
                {
                    "expected_key_point": "An epoch is one pass through the dataset.",
                    "importance": "required",
                    "status": "covered",
                    "evidence_quote": "one complete pass through the entire training dataset",
                }
            ],
        },
        "gemini": {
            "available": True,
            "status": "completed",
            "assessment_source": "gemini",
            "correctness": "correct",
            "key_points_coverage": 0.6,
            "key_points": [
                {
                    "index": 1,
                    "importance": "required",
                    "status": "covered",
                    "evidence_quote": "one complete pass through the entire training dataset",
                }
            ],
            "misconception_candidates": [],
        },
        "mastery_status": "not_established",
    }

    with api.db_connection() as conn:
        conn.execute(
            """INSERT INTO sessions (
                session_id, learner_id, concept_id, question_id,
                question_text, status, student_answer,
                prediction_json, feedback_json,
                follow_up_answer, follow_up_status,
                follow_up_assessment_json, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                "legacy-session",
                api.LOCAL_LEARNER_ID,
                "GD_01",
                "GD_01_Q001",
                "Explain learning rate and epochs.",
                "answer_evaluated",
                "Learning rate controls the number of epochs, while epochs control update size.",
                api.json.dumps(legacy_prediction),
                api.json.dumps(legacy_feedback),
                "Learning rate controls the number of training passes.",
                "received_pending_review",
                "",
                "2026-01-01T10:00:00+00:00",
                "2026-01-01T10:00:00+00:00",
            ),
        )

        conn.execute(
            """INSERT INTO sessions (
                session_id, learner_id, concept_id, question_id,
                question_text, status, student_answer,
                prediction_json, feedback_json,
                follow_up_answer, follow_up_status,
                follow_up_assessment_json, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                "gemini-session",
                api.LOCAL_LEARNER_ID,
                "GD_01",
                "GD_01_Q012",
                "Explain the epoch and learning-rate distinction.",
                "answer_evaluated",
                "An epoch represents one complete pass through the entire training dataset. The learning rate controls the size of each parameter update.",
                api.json.dumps(gemini_prediction),
                api.json.dumps(gemini_feedback),
                "",
                "awaiting_response",
                "",
                "2026-01-02T10:00:00+00:00",
                "2026-01-02T10:00:00+00:00",
            ),
        )

    profile = api.build_learner_profile(
        api.LOCAL_LEARNER_ID,
        "GD_01",
    )

    attempts = {
        item["question_id"]: item
        for item in profile["recent_attempts_oldest_to_newest"]
    }

    legacy = attempts["GD_01_Q001"]

    assert legacy["correctness"] == "partially_correct"
    assert legacy["assessment_source"] == "legacy_local_model"
    assert legacy["correctness_provenance"] == "legacy_classifier_label"
    assert legacy["required_key_points_coverage"] is None

    assert (
        legacy["follow_up"]["assessment_status"]
        == "received_pending_review_unassessed"
    )

    assert legacy["follow_up"]["correctness"] == "not_assessed"

    gemini = attempts["GD_01_Q012"]

    assert gemini["correctness"] == "correct"
    assert gemini["assessment_source"] == "gemini_semantic_assessment"
    assert gemini["required_key_points_coverage"] is None
    assert gemini["overall_key_points_coverage"] == 0.6
    assert gemini["coverage_basis"] == "overall_coverage_not_separated"

    assert profile["mastery_status"] == "not_established"
    assert profile["assessment_source_counts"]["legacy_local_model"] == 1
    assert profile["assessment_source_counts"]["gemini_semantic_assessment"] == 1
