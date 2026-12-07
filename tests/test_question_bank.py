from question_bank import QuestionBank


def test_dataset_question_numbers_are_not_treated_as_difficulty():
    bank = QuestionBank.from_dataset()
    questions = bank.questions()
    assert len(questions) == 18
    assert all(item["difficulty"] is None for item in questions)
    assert all(item["difficulty_reviewed"] is False for item in questions)


def test_contrastive_policy_falls_back_to_another_practice_question_honestly(tmp_path):
    from adaptive_policy import AdaptivePolicy
    from learner_store import SQLiteLearnerStore

    bank = QuestionBank([
        {"question_id": "q1", "concept": "Concept", "question": "Define it.", "correct_answer": "A",
         "difficulty": None, "difficulty_reviewed": False, "activity_type": "practice"},
        {"question_id": "q2", "concept": "Concept", "question": "Explain it.", "correct_answer": "A",
         "difficulty": None, "difficulty_reviewed": False, "activity_type": "practice"},
    ])
    store = SQLiteLearnerStore(tmp_path / "learners.db")
    for qid in ("q1", "q2"):
        store.record_attempt("s1", qid, qid, "wrong", {
            "predicted": "misconception_a", "decision": "misconception_hint", "confidence": .9,
            "tau": .65, "update_mastery": True,
        }, concept="Concept")
    recommendation = AdaptivePolicy(store, bank).recommend("s1", "q2", "misconception_hint", "misconception_a")
    assert recommendation["action"] == "additional_practice"
    assert recommendation["question"]["question_id"] == "q1"
    assert "another practice question" in recommendation["message"]


def test_unrated_bank_never_claims_easier_or_harder_questions(tmp_path):
    from adaptive_policy import AdaptivePolicy
    from learner_store import SQLiteLearnerStore

    bank = QuestionBank([
        {"question_id": "q1", "concept": "Concept", "question": "Define it.", "correct_answer": "A",
         "difficulty": None, "difficulty_reviewed": False, "activity_type": "practice"},
        {"question_id": "q2", "concept": "Concept", "question": "Explain it.", "correct_answer": "A",
         "difficulty": None, "difficulty_reviewed": False, "activity_type": "practice"},
    ])
    store = SQLiteLearnerStore(tmp_path / "learners.db")
    for qid, decision, prediction, review_id, final_label in (
        ("q1", "needs_review", "misconception_a", "r1", "misconception_a"),
        ("q2", "needs_review", "misconception_a", "r2", "misconception_a"),
    ):
        result = {"predicted": prediction, "decision": decision, "confidence": .4,
                  "tau": .65, "update_mastery": False, "review_id": review_id}
        store.record_attempt("weak", qid, qid, "answer", result, concept="Concept")
        store.apply_teacher_review({"review_id": review_id, "final_label": final_label})

    weak = AdaptivePolicy(store, bank).recommend("weak", "q1", "accept_correct", "correct")
    assert weak["action"] == "practice_difficulty_unrated"
    assert weak["question"] is not None
    assert "cannot safely choose an easier" in weak["message"]

    for qid in ("q1", "q2"):
        store.record_attempt("strong", qid, qid, "answer", {
            "predicted": "correct", "decision": "accept_correct", "confidence": .95,
            "tau": .65, "update_mastery": True,
        }, concept="Concept")
    strong = AdaptivePolicy(store, bank).recommend("strong", "q2", "accept_correct", "correct")
    assert strong["action"] == "practice_difficulty_unrated"
    assert "cannot safely choose a harder" in strong["message"]
