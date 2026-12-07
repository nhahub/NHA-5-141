"""The out-of-domain guard rejects irrelevant, mixed-language, and contentless answers."""
import json
from pathlib import Path

import pytest

from adaptive_engine import DecisionEngine
from review_store import SQLiteReviewStore

ROOT = Path(__file__).resolve().parent.parent
needs_artifacts = pytest.mark.skipif(
    not (ROOT / "results" / "calibrated_model.joblib").exists(), reason="needs results/"
)


@pytest.fixture
def engine(tmp_path):
    cfg = json.loads((ROOT / "results" / "threshold.json").read_text(encoding="utf-8"))
    return DecisionEngine(review_store=SQLiteReviewStore(tmp_path / "reviews.db", cfg["classes"]))


@needs_artifacts
@pytest.mark.parametrize("answer", [
    "Paris is the capital of France.",
    "I like football and the weather is nice.",
    "It depends.",
    "No.",
    "el model bye7fa4 el data w yefshal f el test",
    "المودل بيحفظ البيانات وبيفشل على الداتا الجديدة",
    "asdf qwer zxcv",
])
def test_unrecognized_answers_go_to_review_never_to_accept_or_hint(engine, answer):
    result = engine.decide(answer, "guard-q1")
    assert result["decision"] == "needs_review", result
    assert result["review_reason"] in {"answer_not_recognized", "explicit_uncertainty"}
    assert result["update_mastery"] is False


@needs_artifacts
@pytest.mark.parametrize("answer,expected", [
    ("It overfits: training error drops while test error rises, so use regularization.", "accept_correct"),
    ("A bigger k always gives better accuracy because more neighbors vote.", "misconception_hint"),
])
def test_in_domain_answers_still_reach_the_classifier(engine, answer, expected):
    result = engine.decide(answer, "guard-q2")
    assert result.get("review_reason") is None
    assert result["decision"] == expected


@needs_artifacts
@pytest.mark.skipif(not (ROOT / "data" / "misconceptions.csv").exists(), reason="needs data/")
def test_guard_does_not_flag_validation_answers_as_unrecognized(engine):
    from decision_layer import get_splits

    _, _, validation, _ = get_splits()
    flagged = [answer for answer in validation.student_answer
               if engine._input_review_reason(answer) == "answer_not_recognized"]
    assert flagged == []
