import pandas as pd
import pytest

from question_bank import QuestionBank


def dataset_file(tmp_path):
    path = tmp_path / "misconceptions.csv"
    pd.DataFrame([
        {"base_id": 1, "concept": "Concept A", "question_id": "q1", "question": "Define A.",
         "correct_answer": "A is a concept.", "student_answer": "A", "label": "correct", "source": "test"},
        {"base_id": 2, "concept": "Concept A", "question_id": "q1", "question": "Define A.",
         "correct_answer": "A is a concept.", "student_answer": "B", "label": "concept_error", "source": "test"},
    ]).to_csv(path, index=False)
    return path


def metadata_row(**overrides):
    row = {
        "question_id": "q1", "concept": "Concept A", "question": "Define A.",
        "question_type": "written", "answer_options": "", "correct_option": "",
        "correct_answer": "A is a concept.", "rubric": "Mentions its defining property.",
        "difficulty": 2, "difficulty_reviewed": True, "activity_type": "concept_check",
        "source": "course lesson 1", "reviewer": "teacher_1", "reviewed_at": "2026-11-27",
    }
    row.update(overrides)
    return row


def test_teacher_reviewed_metadata_rates_existing_and_adds_question(tmp_path):
    dataset = dataset_file(tmp_path)
    metadata = tmp_path / "question_bank_reviewed.csv"
    rows = [metadata_row(), metadata_row(
        question_id="q2", question="Apply A to this example.", correct_answer="A applies here.",
        difficulty=4, activity_type="application",
    ), metadata_row(question_id="draft", difficulty_reviewed=False)]
    pd.DataFrame(rows).to_csv(metadata, index=False)

    bank = QuestionBank.from_dataset(dataset, metadata)
    assert len(bank.questions()) == 2
    rated = bank.get("q1")
    assert rated["difficulty"] == 2 and rated["difficulty_reviewed"] is True
    assert rated["rubric"] == "Mentions its defining property."
    added = bank.get("q2")
    assert added["difficulty"] == 4 and added["concept"] == "Concept A"


def test_reviewed_mcq_metadata_checks_choices_and_answer_key(tmp_path):
    dataset = dataset_file(tmp_path)
    metadata = tmp_path / "question_bank_reviewed.csv"
    pd.DataFrame([metadata_row(
        question_type="mcq", answer_options='["Option A", "Option B", "Option C"]',
        correct_option="B", correct_answer="Option B", question="Choose the right option.",
    )]).to_csv(metadata, index=False)
    data = pd.read_csv(dataset)
    data["question"] = "Choose the right option."
    data.to_csv(dataset, index=False)

    item = QuestionBank.from_dataset(dataset, metadata).get("q1")
    assert item["question_type"] == "mcq"
    assert item["answer_options"] == ["Option A", "Option B", "Option C"]
    assert item["correct_option"] == "B"


def test_reviewed_mcq_requires_correct_answer_to_match_correct_choice(tmp_path):
    dataset = dataset_file(tmp_path)
    data = pd.read_csv(dataset)
    data["question"] = "Choose the right option."
    data.to_csv(dataset, index=False)
    metadata = tmp_path / "question_bank_reviewed.csv"
    pd.DataFrame([metadata_row(
        question_type="mcq", answer_options='["Option A", "Option B"]', correct_option="B",
        correct_answer="Not option B", question="Choose the right option.",
    )]).to_csv(metadata, index=False)
    with pytest.raises(ValueError, match="must match its correct_option text"):
        QuestionBank.from_dataset(dataset, metadata)


@pytest.mark.parametrize("overrides, message", [
    ({"difficulty": 6}, "difficulty must be from 1 to 5"),
    ({"activity_type": "unknown"}, "activity_type must be one of"),
    ({"reviewer": ""}, "missing prompt, answer, rubric, source, reviewer"),
])
def test_invalid_teacher_review_is_rejected(tmp_path, overrides, message):
    dataset = dataset_file(tmp_path)
    metadata = tmp_path / "question_bank_reviewed.csv"
    pd.DataFrame([metadata_row(**overrides)]).to_csv(metadata, index=False)
    with pytest.raises(ValueError, match=message):
        QuestionBank.from_dataset(dataset, metadata)


def test_checked_in_template_does_not_activate_unreviewed_ratings():
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    bank = QuestionBank.from_dataset(reviewed_path=root / "data" / "question_bank_template.csv")
    assert len(bank.questions()) == 18
    assert all(question["difficulty_reviewed"] is False for question in bank.questions())
