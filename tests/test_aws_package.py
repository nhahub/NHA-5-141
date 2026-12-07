import pandas as pd

from aws.build_question_bank import build
from question_bank import QuestionBank


def test_lambda_question_bank_artifact_contains_prompts_but_no_student_answers(tmp_path):
    output = tmp_path / "lambda_question_bank.csv"
    path, count = build(output)
    packaged = pd.read_csv(path)
    bank = QuestionBank.from_question_template(path)

    assert count == 18
    assert len(bank.questions()) == 18
    assert "student_answer" not in packaged.columns
    assert "label" not in packaged.columns
    assert (packaged.difficulty_reviewed == False).all()
