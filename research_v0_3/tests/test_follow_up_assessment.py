import importlib.util
from pathlib import Path

import pytest


ENGINE_PATH = (
    Path(__file__).resolve().parents[1]
    / "backend"
    / "core"
    / "follow_up_assessment_engine_candidate_v0_1.py"
)

spec = importlib.util.spec_from_file_location(
    "follow_up_assessment_candidate",
    ENGINE_PATH,
)
engine = importlib.util.module_from_spec(spec)
spec.loader.exec_module(engine)


@pytest.fixture
def question():
    return {
        "expected_key_points": """
        [
          "A gradient-descent update subtracts the learning-rate-scaled gradient from the current parameters.",
          "The gradient describes the local direction of steepest increase in the loss.",
          "The learning rate controls the size of a parameter update."
        ]
        """
    }


def test_follow_up_detects_improved_surface_coverage(question):
    initial = (
        "Gradient descent updates the model parameters during training."
    )
    follow_up = (
        "The gradient describes the direction of steepest increase in loss. "
        "The learning rate controls the size of a parameter update. "
        "The update subtracts the learning-rate-scaled gradient."
    )

    result = engine.assess_follow_up(question, initial, follow_up)

    assert result["assessment_status"] == "completed_surface_only"
    assert result["comparison"] == "improved_surface_coverage"
    assert result["supported_key_points_delta"] > 0
    assert result["mastery_status"] == "not_established"


def test_follow_up_detects_no_surface_change(question):
    answer = (
        "The gradient describes the direction of steepest increase in loss. "
        "The learning rate controls the size of a parameter update."
    )

    result = engine.assess_follow_up(question, answer, answer)

    assert result["assessment_status"] == "completed_surface_only"
    assert result["comparison"] == "no_measurable_surface_change"
    assert result["supported_key_points_delta"] == 0


def test_short_answers_are_inconclusive(question):
    result = engine.assess_follow_up(
        question,
        "Gradient descent changes parameters.",
        "Yes, I understand.",
    )

    assert result["assessment_status"] == "inconclusive"
    assert result["mastery_status"] == "not_established"


def test_invalid_key_points_fail_closed():
    result = engine.assess_follow_up(
        {"expected_key_points": "not valid json"},
        "This is a sufficiently long initial answer.",
        "This is a sufficiently long follow up answer.",
    )

    assert result["assessment_status"] == "inconclusive"
    assert result["mastery_status"] == "not_established"


def test_surface_assessment_discloses_its_limitations(question):
    answer = (
        "The gradient describes the direction of steepest increase in loss. "
        "The learning rate controls the size of a parameter update."
    )

    result = engine.assess_follow_up(question, answer, answer)

    assert result["assessment_method"] == "lexical_key_point_overlap"
    assert result["semantic_understanding"] == "not_assessed"
    assert result["review_status"] == "pending_human_review"
    assert result["mastery_status"] == "not_established"
    assert result["limitations"]
