import os
import sys
import types

import gemini_integration as integration


def test_gemini_shadow_mode_requires_both_explicit_flags(monkeypatch):
    monkeypatch.delenv("GEMINI_SHADOW_MODE", raising=False)
    monkeypatch.delenv("GEMINI_SYNTHETIC_DATA_ONLY", raising=False)
    assert not integration.gemini_mode_enabled()

    monkeypatch.setenv("GEMINI_SHADOW_MODE", "true")
    assert not integration.gemini_mode_enabled()
    monkeypatch.setenv("GEMINI_SYNTHETIC_DATA_ONLY", "true")
    assert integration.gemini_mode_enabled()


def test_gemini_research_inputs_are_training_split_only_and_contracts_match():
    questions, responses, taxonomy, contracts = integration.load_gemini_research_data()
    assert not questions.empty
    assert set(questions["question_split"]) == {"train"}
    assert set(responses["split"]) <= {"train"}
    contract_ids = {item["misconception_id"] for item in contracts["contracts"]}
    assert contract_ids == set(taxonomy)
    assert len(taxonomy) == 12
    assert integration.sample_answer_for_question(questions.iloc[0]["question_id"])


def test_gemini_assessor_reuses_upstream_client(monkeypatch):
    monkeypatch.delenv("GEMINI_SHADOW_MODE", raising=False)
    monkeypatch.delenv("GEMINI_SYNTHETIC_DATA_ONLY", raising=False)
    calls = {}

    class FakeAnalyzer:
        def __init__(self):
            self.enabled = True
            calls["api_key_during_init"] = os.environ.get("GEMINI_API_KEY")
            calls["model_during_init"] = os.environ.get("GEMINI_MODEL")

        def analyze(self, **kwargs):
            calls.update(kwargs)
            return {"available": True, "status": "completed", "correctness": "correct"}

    module_name = "gemini_support.core.gemini_service_semantic_validation_candidate_v0_4_3"
    fake_module = types.ModuleType(module_name)
    fake_module.GeminiSemanticAnalyzer = FakeAnalyzer
    monkeypatch.setitem(sys.modules, module_name, fake_module)
    question_id = integration.load_gemini_research_data()[0].iloc[0]["question_id"]

    result = integration.run_gemini_assessment(
        question_id, "synthetic sample answer", api_key="fake-test-key", model="fake-model",
        synthetic_opt_in=True,
    )

    assert result["status"] == "completed"
    assert calls["question"]["question_id"] == question_id
    assert calls["student_answer"] == "synthetic sample answer"
    assert calls["evidence_contracts"]["status"] == "DRAFT_NOT_APPROVED_FOR_PRODUCTION"
    assert calls["api_key_during_init"] == "fake-test-key"
    assert os.environ.get("GEMINI_API_KEY") != "fake-test-key"


def test_linear_svc_fallback_reuses_active_engine_without_persisting(monkeypatch):
    import demo_support

    calls = {}

    class FakeEngine:
        def decide(self, **kwargs):
            calls.update(kwargs)
            return {"decision": "accept_correct", "predicted": "correct"}

    monkeypatch.setattr(demo_support, "get_engine", lambda: FakeEngine())
    result = integration.run_linear_svc_fallback("q1", "Question text", "Synthetic answer")

    assert result["decision"] == "accept_correct"
    assert calls["answer"] == "Synthetic answer"
    assert calls["question"] == "Question text"
    assert calls["persist_review"] is False


def test_gemini_failure_automatically_falls_back_to_linear_svc(monkeypatch):
    monkeypatch.setattr(
        integration,
        "run_gemini_assessment",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("provider offline")),
    )
    fallback = {"decision": "needs_review", "predicted": "correct"}
    calls = {}

    def fake_fallback(question_id, question, student_answer):
        calls.update(question_id=question_id, question=question, answer=student_answer)
        return fallback

    monkeypatch.setattr(integration, "run_linear_svc_fallback", fake_fallback)
    outcome = integration.run_gemini_with_fallback(
        "q1", "Question text", "Synthetic answer", api_key="fake-key", model="fake-model"
    )

    assert outcome["provider"] == "linear_svc"
    assert outcome["result"] is fallback
    assert outcome["fallback_reason"].startswith("RuntimeError:")
    assert calls == {"question_id": "q1", "question": "Question text", "answer": "Synthetic answer"}


def test_gemini_unavailable_response_automatically_falls_back(monkeypatch):
    monkeypatch.setattr(
        integration,
        "run_gemini_assessment",
        lambda *args, **kwargs: {
            "available": False,
            "status": "api_error",
            "execution_http_status": 503,
            "execution_error_type": "ServerError",
            "execution_error_message": "The model is experiencing high demand.",
        },
    )
    fallback = {"decision": "accept_correct"}
    monkeypatch.setattr(integration, "run_linear_svc_fallback", lambda *args: fallback)

    outcome = integration.run_gemini_with_fallback(
        "q1", "Question text", "Synthetic answer", api_key="fake-key"
    )

    assert outcome["provider"] == "linear_svc"
    assert outcome["result"] is fallback
    assert "503" in outcome["fallback_reason"]
    assert "high demand" in outcome["fallback_reason"]


def test_missing_gemini_key_uses_linear_svc_fallback(monkeypatch):
    fallback = {"decision": "needs_review", "student_message": "uncertain", "confidence": 0.4}
    calls = []
    monkeypatch.setattr(integration, "run_linear_svc_fallback", lambda *args: calls.append(args) or fallback)
    question_id = integration.load_gemini_research_data()[0].iloc[0]["question_id"]

    outcome = integration.run_gemini_with_fallback(
        question_id, "Question text", "Synthetic answer", api_key="", model="fake-model",
        synthetic_opt_in=True,
    )

    assert outcome["provider"] == "linear_svc"
    assert outcome["result"] is fallback
    assert "API key is required" in outcome["fallback_reason"]
    assert calls == [(question_id, "Question text", "Synthetic answer")]


def test_linear_svc_fallback_withholds_below_threshold_without_saving(monkeypatch, tmp_path):
    import numpy as np
    from adaptive_engine import DecisionEngine
    from review_store import SQLiteReviewStore

    class LowConfidenceModel:
        def predict_proba(self, answers):
            return np.tile([0.55, 0.45], (len(answers), 1))

    store = SQLiteReviewStore(tmp_path / "fallback_review.db", ["correct", "k_effect_knn"])
    engine = DecisionEngine(
        model=LowConfidenceModel(),
        cfg={"tau": 0.65, "class_taus": {}, "classes": ["correct", "k_effect_knn"]},
        review_store=store,
    )
    import demo_support
    monkeypatch.setattr(demo_support, "get_engine", lambda: engine)

    result = integration.run_linear_svc_fallback("q1", "Question text", "Synthetic answer")

    assert result["confidence"] < result["tau"]
    assert result["decision"] == "needs_review"
    assert result["student_message"]
    assert result["review_id"] is None
    assert store.list_all() == []


def test_gemini_503_tries_alternate_model_before_linear_svc(monkeypatch):
    calls = []

    def fake_assess(question_id, answer, *, api_key, model=None, synthetic_opt_in=False):
        calls.append(model)
        if model == "primary-model":
            return {
                "available": False,
                "status": "api_error",
                "execution_http_status": 503,
                "execution_error_message": "high demand",
            }
        return {"available": True, "status": "completed", "correctness": "correct"}

    monkeypatch.setattr(integration, "run_gemini_assessment", fake_assess)
    monkeypatch.setattr(
        integration,
        "run_linear_svc_fallback",
        lambda *args: (_ for _ in ()).throw(AssertionError("LinearSVC should not run if alternate Gemini succeeds")),
    )

    outcome = integration.run_gemini_with_fallback(
        "q1", "Question", "Synthetic answer", api_key="fake-key", model="primary-model"
    )

    assert calls == ["primary-model", integration.GEMINI_503_FALLBACK_MODEL]
    assert outcome["provider"] == "gemini"
    assert outcome["model_used"] == integration.GEMINI_503_FALLBACK_MODEL


def test_student_dashboard_defaults_to_gemini_and_can_choose_linear_svc(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("ADAPTIVE_TUTOR_REVIEW_DB", str(tmp_path / "fallback_reviews.db"))
    from demo_support import get_engine

    get_engine.clear()
    app = AppTest.from_file(str(integration.ROOT / "streamlit_app.py"), default_timeout=30)
    app.run()
    assert not app.exception
    assert app.radio(key="student_provider").value == "Gemini first (automatic LinearSVC fallback)"
    app.radio(key="student_provider").set_value("LinearSVC directly").run()
    assert not app.exception
    assert app.text_area(key="student_question").label == "Question"
    get_engine.clear()


def test_student_gemini_flow_falls_back_when_provider_is_disabled(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest

    monkeypatch.delenv("GEMINI_SHADOW_MODE", raising=False)
    monkeypatch.delenv("GEMINI_SYNTHETIC_DATA_ONLY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("ADAPTIVE_TUTOR_REVIEW_DB", str(tmp_path / "student_fallback_reviews.db"))
    from demo_support import get_engine

    def fake_gemini_fallback(*args, **kwargs):
        assert kwargs["synthetic_opt_in"] is True
        return {
            "provider": "linear_svc",
            "result": {
                "decision": "needs_review",
                "student_message": "Held for review.",
                "review_reason": "answer_not_recognized",
                "confidence": 0.5,
                "tau": 0.65,
            },
            "fallback_reason": "Gemini request failed in test",
        }

    import app_pages.gemini_student as student_page

    monkeypatch.setattr(student_page, "run_gemini_with_fallback", fake_gemini_fallback)

    get_engine.clear()
    app = AppTest.from_file(str(integration.ROOT / "streamlit_app.py"), default_timeout=30)
    app.run()
    assert not app.exception
    app.checkbox(key="gemini_student_privacy_confirmed").set_value(True)
    app.button(key="gemini_student_submit").click().run()
    assert not app.exception
    assert app.session_state["gemini_student_result"]["provider"] == "linear_svc"
    assert not get_engine().reviews.list_pending()
    get_engine.clear()


def test_gemini_fallback_withheld_result_explains_uncertainty_and_hides_guess(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("ADAPTIVE_TUTOR_REVIEW_DB", str(tmp_path / "research_withheld.db"))
    outcome = {
        "provider": "linear_svc",
        "fallback_reason": "Gemini API key is not configured",
        "result": {
            "decision": "needs_review", "predicted": "correct", "confidence": 0.51, "tau": 0.65,
            "student_message": "The model is uncertain. This response has not been judged right or wrong. This research check was not saved.",
        },
    }
    import app_pages.gemini_student as student_page
    from demo_support import get_engine, get_learner_store

    monkeypatch.setattr(student_page, "run_gemini_with_fallback", lambda *args, **kwargs: outcome)
    get_engine.clear()
    get_learner_store.clear()
    app = AppTest.from_file(str(integration.ROOT / "streamlit_app.py"), default_timeout=30).run()
    app.checkbox(key="gemini_student_privacy_confirmed").set_value(True)
    app.button(key="gemini_student_submit").click().run()

    assert not app.exception
    rendered = " ".join([item.value for item in app.info] + [item.value for item in app.caption])
    assert "not been judged right or wrong" in rendered
    assert any(item.label == "Model confidence" and item.value == "51.0%" for item in app.metric)
    assert not any("predicts that your answer is correct" in item.value.lower() for item in app.success)
    assert not any("possible misconception" in item.value.lower() for item in app.warning)
    assert not get_engine().reviews.list_pending()
    assert get_learner_store().list_for_student("student-01") == []
    get_engine.clear()
    get_learner_store.clear()
