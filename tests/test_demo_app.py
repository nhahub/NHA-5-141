from streamlit.testing.v1 import AppTest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_student_history_does_not_call_automatic_results_pending():
    from demo_support import teacher_review_status

    assert teacher_review_status("needs_review", None) == "Waiting for teacher review"
    assert teacher_review_status("accept_correct", None) == "Automatic result; not sent to teacher"
    assert teacher_review_status("misconception_hint", None) == "Automatic result; not sent to teacher"
    assert teacher_review_status("needs_review", "incorrect") == "Incorrect"


def test_student_dashboard_renders_with_project_model(monkeypatch, tmp_path):
    monkeypatch.setenv("ADAPTIVE_TUTOR_REVIEW_DB", str(tmp_path / "student_reviews.db"))
    from demo_support import get_engine, get_learner_store

    get_engine.clear()
    get_learner_store.clear()
    app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=30).run()
    assert not app.exception
    assert "Student dashboard" in [item.value for item in app.title]
    app.radio(key="student_provider").set_value("LinearSVC directly").run()
    app.text_area(key="student_question").set_value("What is the purpose of max pooling?")
    app.text_area(key="student_answer").set_value(
        "It downsamples the feature map and keeps the strongest activations in each window."
    )
    app.button(key="submit_answer").click().run()
    assert not app.exception
    assert "last_student_result" in app.session_state
    attempts = get_learner_store().list_for_student("student-01")
    assert len(attempts) == 1
    assert attempts[0]["question"] == "What is the purpose of max pooling?"
    get_engine.clear()
    get_learner_store.clear()


def test_linear_svc_direct_withheld_answer_is_saved_for_teacher_review(monkeypatch, tmp_path):
    monkeypatch.setenv("ADAPTIVE_TUTOR_REVIEW_DB", str(tmp_path / "student_withheld.db"))
    from demo_support import get_engine, get_learner_store

    get_engine.clear()
    get_learner_store.clear()
    app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=30).run()
    app.radio(key="student_provider").set_value("LinearSVC directly").run()
    app.text_area(key="student_question").set_value("What is the purpose of max pooling?")
    app.text_area(key="student_answer").set_value("I am not sure.")
    app.button(key="submit_answer").click().run()

    assert not app.exception
    assert "not been judged right or wrong" in " ".join(item.value for item in app.info)
    attempts = get_learner_store().list_for_student("student-01")
    assert len(attempts) == 1
    assert attempts[0]["decision"] == "needs_review"
    assert attempts[0]["review_id"]
    assert len(get_engine().reviews.list_pending()) == 1
    get_engine.clear()
    get_learner_store.clear()


def test_teacher_dashboard_renders_project_metrics_and_queue(monkeypatch, tmp_path):
    monkeypatch.setenv("ADAPTIVE_TUTOR_REVIEW_DB", str(tmp_path / "teacher_reviews.db"))
    monkeypatch.setenv("ADAPTIVE_TUTOR_GENERATED_QUESTION_DB", str(tmp_path / "generated_questions.db"))
    from demo_support import get_engine, load_project_metrics
    from demo_support import get_generated_question_store, get_question_generation_service

    get_engine.clear()
    load_project_metrics.clear()
    get_generated_question_store.clear()
    get_question_generation_service.clear()
    app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=30)
    app.switch_page("app_pages/teacher.py").run()
    assert not app.exception
    assert "Teacher dashboard" in [item.value for item in app.title]
    assert "Held-out test coverage" in [item.label for item in app.metric]
    get_engine.clear()
    load_project_metrics.clear()
    get_generated_question_store.clear()
    get_question_generation_service.clear()


def test_teacher_question_generation_is_opt_in_and_queue_renders(monkeypatch, tmp_path):
    from demo_support import (
        get_engine, get_generated_question_store, get_learner_store,
        get_question_generation_service,
    )

    monkeypatch.setenv("ADAPTIVE_TUTOR_REVIEW_DB", str(tmp_path / "teacher.db"))
    monkeypatch.setenv("ADAPTIVE_TUTOR_GENERATED_QUESTION_DB", str(tmp_path / "generated.db"))
    monkeypatch.delenv("ADAPTIVE_TUTOR_ENABLE_BEDROCK_QUESTION_GENERATION", raising=False)
    get_engine.clear()
    get_learner_store.clear()
    get_generated_question_store.clear()
    get_question_generation_service.clear()
    store = get_generated_question_store()
    payload = {
        "question_id": "generated-test", "concept": "CNN",
        "question": "How does pooling reduce the spatial dimensions in a CNN?",
        "correct_answer": "It reduces spatial dimensions.", "rubric": "Award credit for identifying reduced spatial dimensions.",
        "question_type": "written", "answer_options": [], "correct_option": None,
        "difficulty": 2, "key_points": ["spatial dimensions"],
        "source_reference": "It reduces spatial dimensions.",
    }
    store.add_pending("generated-test", payload, {
        "valid": True, "validation_status": "semantic_check_unavailable_human_review_required",
        "approval_status": "pending_teacher_review", "requires_human_review": True,
    })
    app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=30)
    app.switch_page("app_pages/teacher.py").run()
    assert not app.exception
    assert any("disabled by default" in item.value.lower() for item in app.info)
    assert any("How does pooling reduce" in str(item.value) for item in app.get("markdown"))
    assert "Approve and add to question bank" in [item.label for item in app.button]
    get_engine.clear()
    get_learner_store.clear()
    get_generated_question_store.clear()
    get_question_generation_service.clear()


def test_teacher_can_save_a_human_label_and_feedback(monkeypatch, tmp_path):
    import json

    from demo_support import get_engine, get_learner_store
    from review_store import SQLiteReviewStore

    database = tmp_path / "teacher_save.db"
    monkeypatch.setenv("ADAPTIVE_TUTOR_REVIEW_DB", str(database))
    cfg = json.loads((ROOT / "results" / "threshold.json").read_text(encoding="utf-8"))
    store = SQLiteReviewStore(database, cfg["classes"])
    review_id = store.add(
        "It downsamples the feature map.",
        "demo-q-pool",
        "pooling_function_confusion",
        .48,
        question="What does max pooling do?",
        student_id="student-1",
    )
    get_learner_store.clear()
    get_learner_store().record_attempt(
        "student-1", "demo-q-pool", "What does max pooling do?", "It downsamples the feature map.",
        {"predicted": "pooling_function_confusion", "decision": "needs_review", "confidence": .48,
         "tau": .65, "review_id": review_id},
    )

    get_engine.clear()
    app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=30)
    app.switch_page("app_pages/teacher.py").run()
    assert not app.exception
    app.selectbox(key="review_final_label").set_value("correct")
    app.text_input(key="reviewer_name").set_value("Teacher demo")
    app.text_area(key="teacher_feedback").set_value("Thanks for explaining the downsampling step.")
    app.button(key="save_teacher_review").click().run()
    assert not app.exception

    saved = store.get(review_id)
    assert saved["status"] == "reviewed"
    assert saved["final_label"] == "correct"
    assert saved["reviewer_id"] == "Teacher demo"
    assert saved["reviewer_feedback"] == "Thanks for explaining the downsampling step."
    learner_attempt = get_learner_store().list_for_student("student-1")[0]
    assert learner_attempt["final_label"] == "correct"
    assert learner_attempt["reviewer_feedback"] == "Thanks for explaining the downsampling step."
    get_engine.clear()
    get_learner_store.clear()


def test_teacher_can_mark_generic_incorrect_without_adding_model_class(monkeypatch, tmp_path):
    import json

    from demo_support import get_engine, get_learner_store
    from review_store import SQLiteReviewStore

    database = tmp_path / "teacher_incorrect.db"
    monkeypatch.setenv("ADAPTIVE_TUTOR_REVIEW_DB", str(database))
    cfg = json.loads((ROOT / "results" / "threshold.json").read_text(encoding="utf-8"))
    store = SQLiteReviewStore(database, cfg["classes"])
    review_id = store.add("basmala", "cnn-q1", "correct", .81, question="Which CNN layer learns filters?", student_id="student-1")
    get_engine.clear()
    get_learner_store.clear()
    get_learner_store().record_attempt(
        "student-1", "cnn-q1", "Which CNN layer learns filters?", "basmala",
        {"predicted": "correct", "decision": "needs_review", "confidence": .81, "tau": .65,
         "update_mastery": False, "review_id": review_id},
        concept="CNN",
    )

    app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=30)
    app.switch_page("app_pages/teacher.py").run()
    assert not app.exception
    options = app.selectbox(key="review_final_label").options
    assert "Incorrect" in options
    assert "incorrect" not in get_engine().classes
    app.selectbox(key="review_final_label").set_value("incorrect")
    app.button(key="save_teacher_review").click().run()

    assert not app.exception
    assert store.get(review_id)["final_label"] == "incorrect"
    attempt = get_learner_store().list_for_student("student-1")[0]
    assert attempt["final_label"] == "incorrect"
    mastery = get_learner_store().get_mastery("student-1", "CNN")
    assert mastery["correct_evidence"] == 0
    get_engine.clear()
    get_learner_store.clear()


def test_teacher_must_choose_a_label_explicitly(monkeypatch, tmp_path):
    import json

    from demo_support import get_engine, get_learner_store
    from review_store import SQLiteReviewStore

    database = tmp_path / "teacher_explicit.db"
    monkeypatch.setenv("ADAPTIVE_TUTOR_REVIEW_DB", str(database))
    cfg = json.loads((ROOT / "results" / "threshold.json").read_text(encoding="utf-8"))
    store = SQLiteReviewStore(database, cfg["classes"])
    review_id = store.add("an unsure answer", "demo-q-1", "correct", .40, question="Q?", student_id="student-1")
    get_engine.clear()
    get_learner_store.clear()
    app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=30)
    app.switch_page("app_pages/teacher.py").run()
    assert not app.exception
    assert app.selectbox(key="review_final_label").value is None
    app.button(key="save_teacher_review").click().run()
    assert not app.exception
    assert any("choose a final label" in item.value.lower() for item in app.error)
    assert store.get(review_id)["status"] == "pending"
    assert store.get(review_id)["final_label"] is None

    app.selectbox(key="review_final_label").set_value("k_effect_knn")
    app.button(key="save_teacher_review").click().run()
    assert store.get(review_id)["status"] == "reviewed"
    assert store.get(review_id)["final_label"] == "k_effect_knn"
    get_engine.clear()
    get_learner_store.clear()
