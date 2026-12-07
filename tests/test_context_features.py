import pandas as pd
import pytest

from context_features import compose_contextual_text, contextual_inputs


def test_contextual_text_contains_all_three_fields_with_boundaries():
    text = compose_contextual_text(
        "It increases spatial resolution",
        "What does MaxPooling do?",
        "CNN",
    )
    assert "concept: CNN" in text
    assert "question: What does MaxPooling do?" in text
    assert "student answer: It increases spatial resolution" in text


def test_contextual_inputs_preserve_row_order():
    frame = pd.DataFrame([
        {"concept": "CNN", "question": "What is pooling?", "student_answer": "It downsamples."},
        {"concept": "SVM", "question": "What is margin?", "student_answer": "It separates classes."},
    ])
    result = contextual_inputs(frame)
    assert len(result) == 2
    assert result[0].startswith("concept: CNN")
    assert result[1].startswith("concept: SVM")


def test_contextual_inputs_reject_missing_or_empty_context():
    with pytest.raises(ValueError, match="missing fields"):
        contextual_inputs(pd.DataFrame([{"student_answer": "answer"}]))
    with pytest.raises(ValueError, match="non-empty"):
        contextual_inputs(pd.DataFrame([{
            "concept": "CNN", "question": "", "student_answer": "answer"
        }]))


def test_ablation_inputs_select_only_requested_fields_and_keep_row_alignment():
    frame = pd.DataFrame([
        {"concept": "CNN", "question": "What is pooling?", "student_answer": "It downsamples."},
        {"concept": "KNN", "question": "What does k control?", "student_answer": "Neighbor count."},
    ])
    answer = contextual_inputs(frame, include_question=False, include_concept=False)
    question_answer = contextual_inputs(frame, include_question=True, include_concept=False)
    concept_answer = contextual_inputs(frame, include_question=False, include_concept=True)
    assert answer == ["student answer: It downsamples.", "student answer: Neighbor count."]
    assert "question:" in question_answer[0] and "concept:" not in question_answer[0]
    assert "concept: CNN" in concept_answer[0] and "question:" not in concept_answer[0]


def test_missing_selected_context_is_rejected_but_unselected_context_is_not_required():
    frame = pd.DataFrame([{"concept": "CNN", "question": pd.NA, "student_answer": "Pooling downsamples."}])
    with pytest.raises(ValueError, match="question"):
        contextual_inputs(frame)
    assert contextual_inputs(frame, include_question=False, include_concept=True)
    assert contextual_inputs(frame, include_question=False, include_concept=False)
