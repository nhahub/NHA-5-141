"""End-to-end checks for student submission, learner evidence, and next activity."""
import numpy as np
from streamlit.testing.v1 import AppTest

from adaptive_engine import DecisionEngine
from adaptive_policy import AdaptivePolicy
from learner_store import SQLiteLearnerStore
from question_bank import QuestionBank
from review_store import SQLiteReviewStore


ROOT = __import__("pathlib").Path(__file__).resolve().parent.parent
CLASSES = [
    "backprop_vs_forward", "complexity_vs_generalization", "conv_vs_pool", "correct",
    "k_effect_knn", "learning_rate_gd", "loss_vs_accuracy", "margin_vs_memorization",
    "pooling_function_confusion", "regression_vs_classification",
]


class ScriptedModel:
    """Deterministic model double so these tests exercise workflow state transitions."""

    def predict_proba(self, answers):
        rows = []
        for answer in answers:
            text = str(answer).casefold()
            if "misconception" in text:
                chosen, confidence = "k_effect_knn", 0.95
            elif "uncertain" in text:
                chosen, confidence = "correct", 0.55
            else:
                chosen, confidence = "correct", 0.95
            probability = np.full(len(CLASSES), (1 - confidence) / (len(CLASSES) - 1))
            probability[CLASSES.index(chosen)] = confidence
            rows.append(probability)
        return np.asarray(rows)


def _question_bank():
    return QuestionBank([
        {"question_id": "q1", "concept": "KNN", "question": "What does k control in KNN?",
         "correct_answer": "The number of neighbors.", "difficulty": 1, "difficulty_reviewed": True,
         "activity_type": "practice"},
        {"question_id": "q2", "concept": "KNN", "question": "How does k affect a KNN decision?",
         "correct_answer": "It sets the number of neighbors.", "difficulty": 1, "difficulty_reviewed": True,
         "activity_type": "practice"},
        {"question_id": "q3", "concept": "KNN", "question": "Compare small and large k values.",
         "correct_answer": "They use different neighbor counts.", "difficulty": 2, "difficulty_reviewed": True,
         "activity_type": "contrastive"},
    ])


def _student_app(monkeypatch, tmp_path):
    import demo_support

    reviews = SQLiteReviewStore(tmp_path / "reviews.db", CLASSES)
    learners = SQLiteLearnerStore(tmp_path / "learners.db")
    bank = _question_bank()
    engine = DecisionEngine(
        model=ScriptedModel(), cfg={"tau": 0.65, "class_taus": {}, "classes": CLASSES},
        review_store=reviews,
    )
    policy = AdaptivePolicy(learners, bank)
    monkeypatch.setattr(demo_support, "get_engine", lambda: engine)
    monkeypatch.setattr(demo_support, "get_learner_store", lambda: learners)
    monkeypatch.setattr(demo_support, "get_question_bank", lambda: bank)
    monkeypatch.setattr(demo_support, "get_adaptive_policy", lambda: policy)
    app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=30).run()
    app.radio(key="student_provider").set_value("LinearSVC directly").run()
    return app, engine, learners


def _submit(app, question_id, answer):
    app.selectbox(key="question_bank_choice").set_value(question_id).run()
    app.text_area(key="student_answer").set_value(answer)
    app.button(key="submit_answer").click().run()
    assert not app.exception
    return app.session_state["last_student_result"]


def test_correct_answers_update_mastery_and_next_interaction_uses_it(monkeypatch, tmp_path):
    app, engine, learners = _student_app(monkeypatch, tmp_path)
    first = _submit(app, "q1", "A correct explanation of the neighbor count.")

    assert first["result"]["decision"] == "accept_correct"
    assert first["recommendation"]["action"] == "same_concept_practice"
    assert learners.get_mastery("student-01", "KNN")["score"] == 1.0

    next_question_id = first["recommendation"]["question"]["question_id"]
    app.button(key="use_next_activity").click().run()
    second = _submit(app, next_question_id, "Another correct explanation of neighbors.")

    assert second["result"]["decision"] == "accept_correct"
    assert second["recommendation"]["mastery"]["total_evidence"] == 2
    assert second["recommendation"]["mastery"]["score"] == 1.0
    assert second["recommendation"]["action"] == "harder_question"
    assert second["recommendation"]["question"]["question_id"] == "q3"
    assert len(learners.list_for_student("student-01")) == 2


def test_repeated_misconception_uses_updated_history_for_contrastive_activity(monkeypatch, tmp_path):
    app, engine, learners = _student_app(monkeypatch, tmp_path)
    first = _submit(app, "q1", "This misconception says larger k is always better.")

    assert first["result"]["decision"] == "misconception_hint"
    assert first["recommendation"]["action"] == "targeted_practice"
    next_question_id = first["recommendation"]["question"]["question_id"]
    app.button(key="use_next_activity").click().run()
    second = _submit(app, next_question_id, "The same misconception says larger k is always better.")

    assert second["result"]["decision"] == "misconception_hint"
    assert second["recommendation"]["action"] == "contrastive_question"
    assert second["recommendation"]["question"]["question_id"] == "q3"
    assert learners.get_mastery("student-01", "KNN")["total_evidence"] == 2
    assert len(learners.list_for_student("student-01")) == 2


def test_uncertain_answer_does_not_update_mastery_or_offer_next_activity(monkeypatch, tmp_path):
    app, engine, learners = _student_app(monkeypatch, tmp_path)
    saved = _submit(app, "q1", "I am uncertain about this answer.")

    assert saved["result"]["decision"] == "needs_review"
    assert saved["recommendation"]["action"] == "await_teacher_review"
    assert saved["recommendation"]["question"] is None
    assert saved["recommendation"]["mastery"]["total_evidence"] == 0
    assert learners.get_mastery("student-01", "KNN")["total_evidence"] == 0
    assert len(engine.reviews.list_pending()) == 1
    assert len(learners.list_for_student("student-01")) == 1
