import pytest

from question_validation import validate_generated_payload, validate_question


def written(question_id="q1", **overrides):
    item = {
        "question_id": question_id,
        "concept": "CNN",
        "question": "How does MaxPooling reduce a CNN feature map?",
        "correct_answer": "It reduces spatial dimensions by selecting maximum activations in local windows.",
        "rubric": "Award credit for reducing spatial dimensions and selecting maximum activations in each local window.",
        "question_type": "written",
        "answer_options": [],
        "correct_option": None,
        "difficulty": 2,
        "key_points": ["reducing spatial dimensions", "selecting maximum activations"],
        "source_reference": "It reduces spatial dimensions by selecting maximum activations in local windows.",
    }
    item.update(overrides)
    return item


def generated(items):
    return validate_generated_payload(
        items,
        known_concepts={"CNN"},
        reference_answers={"CNN": [written()["source_reference"]]},
    )


def test_valid_written_question_passes_structural_validation():
    assert validate_question(written()) == []


def test_mcq_requires_distinct_options_and_matching_answer_key():
    item = written(
        question_type="mcq",
        answer_options=["Downsamples the feature map", "Downsamples the feature map", "Learns filters"],
        correct_option="A",
        correct_answer="Downsamples the feature map",
    )
    errors = validate_question(item)
    assert any("distinct" in error for error in errors)


def test_mcq_rejects_mismatched_answer_key():
    item = written(
        question_type="mcq",
        answer_options=["Learns filters", "Downsamples the feature map"],
        correct_option="A",
        correct_answer="Downsamples the feature map",
    )
    assert any("must match" in error for error in validate_question(item))


def test_written_question_rejects_mcq_fields():
    item = written(answer_options=["A", "B"], correct_option="A")
    assert any("written questions" in error for error in validate_question(item))


def test_duplicate_prompts_are_rejected_even_with_different_ids():
    item = written("q2")
    errors = validate_question(item, [written("q1")])
    assert any("duplicates prompt" in error for error in errors)


def test_generated_batch_is_marked_pending_human_review():
    result = generated([written("q1"), written("q2", question="How do convolution filters extract CNN features?")])
    assert result["valid"] is True
    assert result["requires_human_review"] is True
    assert result["approval_status"] == "pending_teacher_review"
    assert result["validation_status"] == "valid_pending_teacher_review"


def test_generated_batch_rejects_duplicate_ids_and_invalid_json():
    result = generated([written("q1"), written("q1", question="How do filters extract CNN features?")])
    assert result["valid"] is False
    assert any("duplicate question_id" in error for error in result["errors"])
    assert validate_generated_payload("{not-json")["valid"] is False


def test_generated_question_requires_known_concept_and_reference_backed_key():
    item = written(concept="Unknown", source_reference="invented fact")
    result = generated([item])
    assert result["valid"] is False
    assert any("known concept" in error for error in result["errors"])
    assert any("existing reference answer" in error for error in result["errors"])


def test_generated_question_rejects_invalid_difficulty_and_incomplete_rubric():
    item = written(difficulty=2.5, key_points=["reducing spatial dimensions", "unsupported criterion"])
    result = generated([item])
    assert result["valid"] is False
    assert any("difficulty must be an integer" in error for error in result["errors"])
    assert any("cover every required key_point" in error for error in result["errors"])


def test_generated_question_rejects_underspecified_prompt_and_placeholders():
    item = written(question="What is it? [insert concept]")
    result = generated([item])
    assert result["valid"] is False
    assert any("placeholder" in error for error in result["errors"])
    assert any("underspecified" in error or "ambiguous" in error for error in result["errors"])


def test_generated_mcq_requires_one_correct_option_and_nonempty_unique_choices():
    item = written(
        question_type="mcq", answer_options=["Downsamples maps", "Downsamples maps", "Learns filters"],
        correct_option="A", correct_answer="Downsamples maps", key_points=[],
    )
    result = generated([item])
    assert result["valid"] is False
    assert any("distinct" in error for error in result["errors"])
    item["answer_options"] = ["Downsamples maps", "Learns filters"]
    item["correct_options"] = ["A", "B"]
    result = generated([item])
    assert result["valid"] is False
    assert any("exactly one" in error for error in result["errors"])


def test_json_markdown_fence_is_parsed_but_still_pending_review():
    result = generated(f"```json\n{__import__('json').dumps(written())}\n```")
    assert result["valid"] is True
    assert result["approval_status"] == "pending_teacher_review"
