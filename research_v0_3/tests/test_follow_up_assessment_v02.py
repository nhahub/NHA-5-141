from follow_up_assessment_engine_candidate_v0_2 import assess_follow_up

def record(points):
    return {"expected_key_points": points}

def test_detects_surface_coverage_improvement():
    result = assess_follow_up(
        record(["Gradient descent updates model weights to reduce loss"]),
        "The model is trained using examples from the dataset.",
        "Gradient descent updates weights and reduces the loss during training."
    )
    assert result["assessment_status"] == "completed_surface_only"
    assert result["comparison"] == "improved_surface_coverage"
    assert result["mastery_status"] == "not_established"

def test_alias_phrase_is_detected():
    result = assess_follow_up(
        record(["The learning rate controls the size of each parameter update"]),
        "The model learns from data during training.",
        "The step size controls how large each update is."
    )
    assert result["assessment_status"] == "completed_surface_only"
    assert result["follow_up_assessment"]["supported_key_points"] == 1

def test_short_answer_is_inconclusive():
    result = assess_follow_up(
        record(["Regression predicts continuous numerical values"]),
        "It predicts values.",
        "Numbers."
    )
    assert result["assessment_status"] == "inconclusive"
    assert result["mastery_status"] == "not_established"

def test_invalid_key_points_fail_closed():
    result = assess_follow_up(
        record("not valid json ["),
        "A sufficiently long answer for testing.",
        "Another sufficiently long answer for testing."
    )
    assert result["assessment_status"] == "inconclusive"

def test_no_change_is_reported():
    answer = "Gradient descent updates weights to reduce the loss."
    result = assess_follow_up(
        record(["Gradient descent updates weights to reduce loss"]),
        answer,
        answer
    )
    assert result["comparison"] == "no_measurable_surface_change"
    assert result["review_status"] == "pending_human_review"
