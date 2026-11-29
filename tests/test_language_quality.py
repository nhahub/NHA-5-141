import json

import pandas as pd
import pytest

from scripts.v3_qa import _language_text_issues, audit_language_quality


@pytest.mark.parametrize(
    "bad_text",
    [
        "The modelcomparison is incomplete.",
        "The developmentprocess needs review.",
        "The evidence restson an assumption.",
        "The partitionthat was selected is incorrect.",
        "The model failed afterfitting.",
        "The bottleis empty.",
    ],
)
def test_known_joined_words_are_detected(bad_text):
    assert "known_joined_words" in _language_text_issues(bad_text)


def test_valid_technical_names_are_not_flagged():
    text = "LogisticRegression uses sizeof only as a C++ operator."
    assert _language_text_issues(text) == []


def test_missing_space_after_punctuation_is_detected():
    assert "punctuation_without_space" in _language_text_issues(
        "The result is measure.I will check it."
    )


def test_lowercase_sentence_start_is_detected():
    assert "lowercase_sentence_start" in _language_text_issues(
        "The model converged. however, validation is still needed."
    )


def test_placeholder_is_detected():
    assert "placeholder" in _language_text_issues(
        "TODO: add the missing explanation."
    )


def write_minimal_dataset(root, answer, key_points):
    processed = root / "data" / "processed"
    processed.mkdir(parents=True)
    (root / "reports").mkdir(parents=True)

    pd.DataFrame([
        {"response_id": "R001", "student_answer": answer}
    ]).to_csv(
        processed / "responses_master.csv",
        index=False,
        encoding="utf-8-sig",
    )

    pd.DataFrame([{
        "question_id": "Q001",
        "question_text": "Explain gradient descent.",
        "reference_answer": "Gradient descent minimizes an objective.",
        "expected_key_points": key_points,
    }]).to_csv(
        processed / "questions.csv",
        index=False,
        encoding="utf-8-sig",
    )


def read_report(root):
    return json.loads(
        (root / "reports" / "language_quality_audit.json").read_text(
            encoding="utf-8"
        )
    )


def test_valid_json_key_points_pass_without_bracket_false_positive(tmp_path):
    write_minimal_dataset(
        tmp_path,
        "Gradient descent updates parameters using the negative gradient.",
        json.dumps([
            "The update uses the negative gradient.",
            "The learning rate controls the update size.",
        ]),
    )

    exit_code = audit_language_quality(tmp_path)
    report = read_report(tmp_path)

    assert exit_code == 0
    assert report["status"] == "PASS"
    assert report["details"]["json_arrays_checked"] == 1
    assert report["details"]["fields_checked"]["expected_key_points"] == 2
    assert report["details"]["issues"] == 0


def test_invalid_key_points_json_fails(tmp_path):
    write_minimal_dataset(
        tmp_path,
        "This is a valid answer.",
        '["A valid point", invalid JSON]',
    )

    exit_code = audit_language_quality(tmp_path)
    report = read_report(tmp_path)

    assert exit_code == 1
    assert report["status"] == "FAIL"
    assert any(
        issue[2] == "invalid_json"
        for issue in report["details"]["examples"]
    )


def test_placeholder_inside_key_point_fails(tmp_path):
    write_minimal_dataset(
        tmp_path,
        "This is a valid answer.",
        json.dumps(["TODO: add the actual key point."]),
    )

    exit_code = audit_language_quality(tmp_path)
    report = read_report(tmp_path)

    assert exit_code == 1
    assert report["status"] == "FAIL"
    assert any(
        issue[2] == "placeholder"
        for issue in report["details"]["examples"]
    )


def test_joined_word_in_student_answer_fails(tmp_path):
    write_minimal_dataset(
        tmp_path,
        "The modelcomparison is incomplete.",
        json.dumps(["Compare the model using validation data."]),
    )

    exit_code = audit_language_quality(tmp_path)
    report = read_report(tmp_path)

    assert exit_code == 1
    assert report["status"] == "FAIL"
    assert any(
        issue[2] == "known_joined_words"
        for issue in report["details"]["examples"]
    )
