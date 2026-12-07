from adaptive_policy import AdaptivePolicy
from learner_store import SQLiteLearnerStore
from question_bank import QuestionBank


def bank():
    return QuestionBank([
        {"question_id": "q1", "concept": "Concept", "question": "Define concept.",
         "correct_answer": "A", "difficulty": 1, "difficulty_reviewed": True, "activity_type": "concept_check"},
        {"question_id": "q2", "concept": "Concept", "question": "Explain concept in context.",
         "correct_answer": "A", "difficulty": 1, "difficulty_reviewed": True, "activity_type": "concept_check"},
        {"question_id": "q3", "concept": "Concept", "question": "Compare concept with its neighbor.",
         "correct_answer": "A", "difficulty": 2, "difficulty_reviewed": True, "activity_type": "contrastive"},
        {"question_id": "q4", "concept": "Concept", "question": "Solve a multi-step application.",
         "correct_answer": "A", "difficulty": 3, "difficulty_reviewed": True, "activity_type": "application"},
    ])


def record(store, student_id, question_id, decision, predicted, review_id=None, final_label=None):
    result = {
        "predicted": predicted,
        "decision": decision,
        "confidence": .9,
        "tau": .65,
        "update_mastery": decision in ("accept_correct", "misconception_hint"),
    }
    if review_id:
        result["review_id"] = review_id
    store.record_attempt(student_id, question_id, question_id, "student response", result, concept="Concept")
    if final_label is not None:
        store.apply_teacher_review({"review_id": review_id, "final_label": final_label})


def test_new_and_repeated_misconceptions_choose_practice_then_contrastive(tmp_path):
    store = SQLiteLearnerStore(tmp_path / "learners.db")
    policy = AdaptivePolicy(store, bank())
    record(store, "s1", "q1", "misconception_hint", "misconception_a")
    first = policy.recommend("s1", "q1", "misconception_hint", "misconception_a")
    assert first["action"] == "targeted_practice"
    assert first["question"]["question_id"] == "q2"

    record(store, "s1", "q2", "misconception_hint", "misconception_a")
    repeated = policy.recommend("s1", "q2", "misconception_hint", "misconception_a")
    assert repeated["action"] == "contrastive_question"
    assert repeated["question"]["question_id"] == "q3"


def test_pending_review_does_not_choose_or_update_mastery(tmp_path):
    store = SQLiteLearnerStore(tmp_path / "learners.db")
    policy = AdaptivePolicy(store, bank())
    record(store, "s1", "q1", "needs_review", "correct", review_id="r1")
    recommendation = policy.recommend("s1", "q1", "needs_review", "correct")
    assert recommendation["action"] == "await_teacher_review"
    assert recommendation["question"] is None
    assert recommendation["mastery"]["total_evidence"] == 0


def test_weak_confirmed_performance_selects_easier_and_mastery_selects_harder(tmp_path):
    store = SQLiteLearnerStore(tmp_path / "learners.db")
    policy = AdaptivePolicy(store, bank())
    record(store, "weak", "q1", "needs_review", "misconception_a", "w1", "misconception_a")
    record(store, "weak", "q2", "needs_review", "misconception_a", "w2", "misconception_a")
    easier = policy.recommend("weak", "q4", "accept_correct", "correct")
    assert easier["action"] == "easier_question"
    assert easier["question"]["difficulty"] < 3

    record(store, "strong", "q1", "accept_correct", "correct")
    record(store, "strong", "q2", "accept_correct", "correct")
    harder = policy.recommend("strong", "q2", "accept_correct", "correct")
    assert harder["action"] == "harder_question"
    assert harder["question"]["question_id"] == "q3"
    assert harder["question"]["difficulty"] > 1


def test_misconception_evidence_prevents_false_mastery_after_mixed_history(tmp_path):
    store = SQLiteLearnerStore(tmp_path / "learners.db")
    policy = AdaptivePolicy(store, bank())
    for qid in ("q1", "q2", "q1"):
        record(store, "mixed", qid, "accept_correct", "correct")
    for qid in ("q1", "q2", "q1"):
        record(store, "mixed", qid, "misconception_hint", "misconception_a")
    record(store, "mixed", "q4", "accept_correct", "correct")

    recommendation = policy.recommend("mixed", "q4", "accept_correct", "correct")
    assert recommendation["mastery"]["total_evidence"] == 7
    assert recommendation["mastery"]["correct_evidence"] == 4
    assert recommendation["mastery"]["score"] == 4 / 7
    assert recommendation["action"] != "harder_question"
