import pandas as pd
import pytest

from intake_validator import INTAKE_COLUMNS, prepare_files, validate_and_split
from question_bank import BASE, QuestionBank


def bank():
    return QuestionBank([
        {"question_id": "a1", "concept": "A", "question": "Question A1?", "correct_answer": "Answer A1",
         "difficulty": None, "difficulty_reviewed": False, "activity_type": "practice"},
        {"question_id": "a2", "concept": "A", "question": "Question A2?", "correct_answer": "Answer A2",
         "difficulty": None, "difficulty_reviewed": False, "activity_type": "practice"},
        {"question_id": "b1", "concept": "B", "question": "Question B1?", "correct_answer": "Answer B1",
         "difficulty": None, "difficulty_reviewed": False, "activity_type": "practice"},
    ])


def row(response_id, qid, question, answer, label="correct", **extra):
    value = {
        "response_id": response_id, "question_id": qid, "question": question,
        "response_type": "written", "selected_option": "", "student_answer": answer,
        "label": label, "source": "teacher_collected",
        "reviewer": "teacher_1", "reviewed_at": "2026-11-27T10:30:00+02:00",
    }
    value.update(extra)
    return value


def test_valid_intake_is_split_by_question_and_uncertain_label_is_allowed():
    frame = pd.DataFrame([
        row("r1", "a1", "Question A1?", "A1 response", "correct"),
        row("r2", "a1", "Question A1?", "uncertain response", "uncertain"),
        row("r3", "a2", "Question A2?", "A2 response", "concept_error"),
        row("r4", "b1", "Question B1?", "B1 response", "correct"),
    ], columns=INTAKE_COLUMNS)
    train, holdout, human_only, manifest = validate_and_split(
        frame, bank(), {"correct", "concept_error"}, seed=7, include_human_only=True,
    )

    assert len(train) + len(holdout) + len(human_only) == 4
    assert "uncertain" not in set(train.label) | set(holdout.label)
    assert list(human_only.label) == ["uncertain"]
    assert set(train.label) | set(holdout.label) == {"correct", "concept_error"}
    assert set(train.question_id).isdisjoint(set(holdout.question_id))
    assert set(train.concept) | set(holdout.concept) == {"A", "B"}
    assert manifest["split_unit"] == "question_id within concept"
    assert "B" in manifest["concepts_without_question_holdout"]
    assert manifest["human_only_outcome_rows"] == 1
    assert manifest["human_only_label_counts"] == {"uncertain": 1}
    assert manifest["question_ids_disjoint"] is True
    assert manifest["response_groups_disjoint"] is True
    assert manifest["source_counts"] == [{
        "source": "teacher_collected", "responses": 4, "model_class_responses": 3,
        "human_only_outcomes": 1, "question_ids": 3,
    }]
    assert manifest["pseudonymous_reviewer_count"] == 1
    assert isinstance(manifest["quality_warnings"], list)
    assert "reviewer" in human_only.columns and "reviewed_at" in human_only.columns
    assert set(train.columns) == {
        "base_id", "concept", "question_id", "question", "correct_answer", "response_type",
        "selected_option", "student_answer", "label", "label_scope", "source", "reviewer", "reviewed_at",
    }


@pytest.mark.parametrize("bad_row, message", [
    (row("r1", "missing", "Unknown?", "Answer"), "unknown or unapproved question_id"),
    (row("r1", "a1", "Wrong prompt", "Answer"), "does not match question_id"),
    (row("r1", "a1", "Question A1?", "Answer", label="needs_review"), "unsupported label"),
    (row("r1", "a1", "Question A1?", "Answer", reviewer=""), "missing values"),
    (row("r1", "a1", "Question A1?", "Answer", reviewed_at="tomorrow"), "ISO date or timestamp"),
])
def test_invalid_intake_rows_are_rejected(bad_row, message):
    frame = pd.DataFrame([bad_row], columns=INTAKE_COLUMNS)
    with pytest.raises(ValueError, match=message):
        validate_and_split(frame, bank(), {"correct", "concept_error"})


def test_duplicate_response_ids_and_duplicate_answers_are_rejected():
    same_id = pd.DataFrame([
        row("r1", "a1", "Question A1?", "First answer"),
        row("r1", "a2", "Question A2?", "Second answer"),
    ], columns=INTAKE_COLUMNS)
    with pytest.raises(ValueError, match="duplicate response_id"):
        validate_and_split(same_id, bank(), {"correct"})

    same_answer = pd.DataFrame([
        row("r1", "a1", "Question A1?", "Same answer"),
        row("r2", "a1", "Question A1?", " same   answer "),
    ], columns=INTAKE_COLUMNS)
    with pytest.raises(ValueError, match="duplicate answer"):
        validate_and_split(same_answer, bank(), {"correct"})


def test_extra_identity_columns_are_rejected():
    frame = pd.DataFrame([row("r1", "a1", "Question A1?", "Answer")])
    frame["student_name"] = "Example Student"
    with pytest.raises(ValueError, match="do not include student identifiers"):
        validate_and_split(frame, bank(), {"correct"})


def test_mcq_selection_and_written_explanation_are_preserved_as_text_features():
    mcq_bank = QuestionBank([{
        "question_id": "mcq1", "concept": "A", "question": "Pick one.", "correct_answer": "Second",
        "question_type": "mcq", "answer_options": ["First", "Second", "Third"], "correct_option": "B",
        "difficulty": None, "difficulty_reviewed": False, "activity_type": "practice",
    }])
    frame = pd.DataFrame([row(
        "r1", "mcq1", "Pick one.", "Because the second option fits.", label="concept_error",
        response_type="mcq", selected_option="b",
    )], columns=INTAKE_COLUMNS)
    train, holdout, _ = validate_and_split(frame, mcq_bank, {"correct", "concept_error"})
    saved = pd.concat([train, holdout]).iloc[0]
    assert saved["response_type"] == "mcq"
    assert saved["selected_option"] == "B"
    assert saved["student_answer"] == "Selected option B: Second. Explanation: Because the second option fits."


def test_mcq_requires_a_valid_option_and_a_reviewed_mcq_question():
    mcq_bank = QuestionBank([{
        "question_id": "mcq1", "concept": "A", "question": "Pick one.", "correct_answer": "Second",
        "question_type": "mcq", "answer_options": ["First", "Second"], "correct_option": "B",
    }])
    invalid_option = pd.DataFrame([row("r1", "mcq1", "Pick one.", "", response_type="mcq", selected_option="C")], columns=INTAKE_COLUMNS)
    with pytest.raises(ValueError, match="selected_option must be one of"):
        validate_and_split(invalid_option, mcq_bank, {"correct"})

    wrong_type = pd.DataFrame([row("r1", "mcq1", "Pick one.", "A written answer")], columns=INTAKE_COLUMNS)
    with pytest.raises(ValueError, match="response_type does not match"):
        validate_and_split(wrong_type, mcq_bank, {"correct"})


def test_misconception_label_must_match_the_question_concept():
    frame = pd.DataFrame([
        row("r1", "a1", "Question A1?", "Pooling confuses convolution.", label="conv_vs_pool"),
    ], columns=INTAKE_COLUMNS)
    with pytest.raises(ValueError, match="does not match question concept"):
        validate_and_split(frame, bank(), {"correct", "conv_vs_pool"})


def test_answer_copied_from_existing_training_data_is_rejected():
    old_answers = pd.read_csv(BASE / "data" / "misconceptions.csv", keep_default_na=False)
    copied_answer = old_answers.iloc[0]["student_answer"]
    frame = pd.DataFrame([row("r1", "a1", "Question A1?", copied_answer)], columns=INTAKE_COLUMNS)
    with pytest.raises(ValueError, match="duplicates an answer from the existing training dataset"):
        validate_and_split(frame, bank(), {"correct"})


def test_answer_with_personal_contact_details_is_rejected():
    frame = pd.DataFrame([row(
        "r1", "a1", "Question A1?",
        "My name is Basmala. Email basmala@example.com and phone +20 100 123 4567.",
    )], columns=INTAKE_COLUMNS)
    with pytest.raises(ValueError, match="personally identifying information"):
        validate_and_split(frame, bank(), {"correct"})


def test_response_id_must_not_be_an_email_address():
    frame = pd.DataFrame([row("student@example.com", "a1", "Question A1?", "A clear answer")], columns=INTAKE_COLUMNS)
    with pytest.raises(ValueError, match="anonymous token"):
        validate_and_split(frame, bank(), {"correct"})


def test_synthetic_source_is_rejected_from_real_response_intake():
    frame = pd.DataFrame([row(
        "r1", "a1", "Question A1?", "A generated answer.", source="gpt-generated",
    )], columns=INTAKE_COLUMNS)
    with pytest.raises(ValueError, match="synthetic or AI-generated source"):
        validate_and_split(frame, bank(), {"correct"})


def test_generic_incorrect_is_preserved_as_human_only_not_a_model_class():
    frame = pd.DataFrame([row("r1", "a1", "Question A1?", "Incorrect but unexplained", "incorrect")], columns=INTAKE_COLUMNS)

    train, holdout, human_only, manifest = validate_and_split(
        frame, bank(), {"correct", "concept_error"}, include_human_only=True,
    )

    assert train.empty and holdout.empty
    assert list(human_only.label) == ["incorrect"]
    assert set(human_only.label_scope) == {"human_only_outcome"}
    assert manifest["human_only_label_counts"] == {"incorrect": 1}
    assert manifest["model_class_rows"] == 0
    assert "No model-class responses remain in the training candidate." in manifest["quality_warnings"]


def test_holdout_manifest_exposes_per_concept_and_label_coverage_warnings():
    frame = pd.DataFrame([
        row("r1", "a1", "Question A1?", "A1 common answer", "correct"),
        row("r2", "a2", "Question A2?", "A2 rare answer", "concept_error"),
    ], columns=INTAKE_COLUMNS)
    _, holdout, manifest = validate_and_split(frame, bank(), {"correct", "concept_error"}, seed=0)

    assert set(holdout.question_id).issubset({"a1", "a2"})
    assert manifest["per_concept_split_coverage"]
    assert manifest["holdout_only_model_labels"] == sorted(set(holdout.label) - set(manifest["train_label_counts"]))
    assert manifest["train_only_model_labels"] == sorted(set(manifest["train_label_counts"]) - set(holdout.label))
    assert manifest["quality_warnings"]


def test_reviewer_metadata_must_be_a_pseudonymous_token():
    frame = pd.DataFrame([row("r1", "a1", "Question A1?", "A clear answer", reviewer="teacher@example.org")], columns=INTAKE_COLUMNS)
    with pytest.raises(ValueError, match="reviewer must be a pseudonymous token"):
        validate_and_split(frame, bank(), {"correct"})


def test_prepare_files_separates_human_outcomes_and_refuses_overwrite(tmp_path):
    frame = pd.DataFrame([
        row("r1", "a1", "Question A1?", "A model class answer", "correct"),
        row("r2", "a1", "Question A1?", "A human-only outcome", "incorrect"),
    ], columns=INTAKE_COLUMNS)
    input_path = tmp_path / "intake.csv"
    output_dir = tmp_path / "prepared"
    frame.to_csv(input_path, index=False)

    manifest = prepare_files(input_path, output_dir, question_bank=bank(), allowed_labels={"correct"})
    assert manifest["validated_rows"] == 2
    assert pd.read_csv(output_dir / "train_candidate.csv").label.tolist() == ["correct"]
    assert pd.read_csv(output_dir / "human_only_outcomes.csv").label.tolist() == ["incorrect"]
    original = (output_dir / "split_manifest.json").read_text(encoding="utf-8")
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        prepare_files(input_path, output_dir, question_bank=bank(), allowed_labels={"correct"})
    assert (output_dir / "split_manifest.json").read_text(encoding="utf-8") == original


@pytest.mark.parametrize("answer", ["...", "x"])
def test_punctuation_only_and_one_letter_answers_are_rejected(answer):
    frame = pd.DataFrame([row("r1", "a1", "Question A1?", answer)], columns=INTAKE_COLUMNS)
    with pytest.raises(ValueError, match="meaningful text"):
        validate_and_split(frame, bank(), {"correct"})
