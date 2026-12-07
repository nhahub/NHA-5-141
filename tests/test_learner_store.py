from learner_store import SQLiteLearnerStore


def test_attempt_history_is_scoped_to_demo_student_id(tmp_path):
    store = SQLiteLearnerStore(tmp_path / "learners.db")
    result = {
        "predicted": "pooling_function_confusion",
        "decision": "needs_review",
        "confidence": .48,
        "tau": .65,
        "review_id": "review-1",
        "student_message": "Your answer was recorded and will be reviewed.",
        "update_mastery": False,
    }
    attempt_id = store.record_attempt(
        "student-1", "q-pool", "What does max pooling do?", "It makes the map larger.", result,
        concept="Pooling",
    )

    first = store.list_for_student("student-1")
    assert len(first) == 1
    assert first[0]["attempt_id"] == attempt_id
    assert first[0]["review_id"] == "review-1"
    assert first[0]["decision"] == "needs_review"
    assert first[0]["final_label"] is None
    assert store.get_mastery("student-1", "Pooling")["score"] is None
    assert store.list_for_student("student-2") == []


def test_teacher_review_is_linked_back_to_student_history(tmp_path):
    store = SQLiteLearnerStore(tmp_path / "learners.db")
    store.record_attempt(
        "student-1", "q-knn", "What changes when k grows?", "Large k is always best.",
        {"predicted": "k_effect_knn", "decision": "needs_review", "confidence": .48,
         "tau": .65, "update_mastery": False, "review_id": "review-2"},
        concept="KNN",
    )
    updated = store.apply_teacher_review({
        "review_id": "review-2", "final_label": "k_effect_knn",
        "reviewer_feedback": "Compare more than one value of k.", "reviewed_at": "2026-11-26T07:00:00+00:00",
    })
    assert updated is True
    saved = store.list_for_student("student-1")[0]
    assert saved["final_label"] == "k_effect_knn"
    assert saved["reviewer_feedback"] == "Compare more than one value of k."
    mastery = store.get_mastery("student-1", "KNN")
    assert mastery["total_evidence"] == 1
    assert mastery["correct_evidence"] == 0
    assert mastery["score"] == 0.0


def test_mastery_counts_confident_hints_as_negative_and_excludes_pending_reviews(tmp_path):
    store = SQLiteLearnerStore(tmp_path / "learners.db")
    store.record_attempt(
        "student-1", "q1", "Question", "A correct response",
        {"predicted": "correct", "decision": "accept_correct", "confidence": .9,
         "tau": .65, "update_mastery": True},
        concept="Concept A",
    )
    store.record_attempt(
        "student-1", "q2", "Question", "A misconception response",
        {"predicted": "concept_misconception", "decision": "misconception_hint", "confidence": .9,
         "tau": .65, "update_mastery": True},
        concept="Concept A",
    )
    store.record_attempt(
        "student-1", "q3", "Question", "An uncertain response",
        {"predicted": "correct", "decision": "needs_review", "confidence": .4,
         "tau": .65, "update_mastery": False, "review_id": "pending-review"},
        concept="Concept A",
    )
    mastery = store.get_mastery("student-1", "Concept A")
    assert mastery["total_evidence"] == 2
    assert mastery["correct_evidence"] == 1
    assert mastery["score"] == .5

    store.apply_teacher_review({"review_id": "pending-review", "final_label": "concept_misconception"})
    mastery = store.get_mastery("student-1", "Concept A")
    assert mastery["total_evidence"] == 3
    assert mastery["correct_evidence"] == 1
    assert mastery["score"] == 1 / 3


def test_many_confident_misconceptions_cannot_leave_mastery_at_one_hundred_percent(tmp_path):
    store = SQLiteLearnerStore(tmp_path / "learners.db")
    store.record_attempt("student-1", "q-good", "Question", "Good answer",
                         {"predicted": "correct", "decision": "accept_correct", "confidence": .9,
                          "tau": .65, "update_mastery": True}, concept="Concept A")
    for index in range(10):
        store.record_attempt("student-1", f"q-wrong-{index}", "Question", "Misconception answer",
                             {"predicted": "concept_misconception", "decision": "misconception_hint",
                              "confidence": .9, "tau": .65, "update_mastery": True}, concept="Concept A")
    mastery = store.get_mastery("student-1", "Concept A")
    assert mastery["total_evidence"] == 11
    assert mastery["correct_evidence"] == 1
    assert mastery["score"] == 1 / 11

