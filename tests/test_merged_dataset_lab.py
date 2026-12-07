from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESEARCH = ROOT / "research_v0_3" / "data"


def test_research_dataset_is_kept_separate_and_reports_source_counts():
    responses = pd.read_csv(RESEARCH / "processed" / "responses_master.csv", usecols=["response_id", "response_origin", "review_status"])
    questions = pd.read_csv(RESEARCH / "processed" / "questions.csv", usecols=["question_id", "concept_id"])
    labels = pd.read_csv(RESEARCH / "processed" / "misconceptions.csv", usecols=["misconception_id"])

    assert len(responses) == 6600
    assert questions.question_id.nunique() == 160
    assert questions.concept_id.nunique() == 4
    assert labels.misconception_id.nunique() == 12
    assert set(responses.response_origin.unique()) == {"synthetic_procedural"}
    assert set(responses.review_status.unique()) == {"pending_human_review"}
    assert (ROOT / "results" / "calibrated_model.joblib").is_file()


def test_calibrated_model_artifact_loads_predicts_and_optionally_matches_original():
    import joblib
    import numpy as np

    original = ROOT.parent / "adaptive_tutor_final" / "results" / "calibrated_model.joblib"
    merged = ROOT / "results" / "calibrated_model.joblib"
    assert merged.is_file()
    assert merged.stat().st_size > 0

    # This is the repository's production calibrated model, not a test-only
    # substitute. Load it and run a real, labelled project sample in CI.
    model = joblib.load(merged)
    dataset = pd.read_csv(ROOT / "data" / "misconceptions.csv").fillna("")
    sample = dataset.loc[dataset.student_answer.astype(str).str.strip().ne(""), "student_answer"].iloc[:1]
    assert len(sample) == 1
    prediction = model.predict(sample)
    probabilities = model.predict_proba(sample)
    assert len(prediction) == 1
    assert str(prediction[0]) in {str(label) for label in model.classes_}
    assert probabilities.shape == (1, len(model.classes_))
    assert np.isfinite(probabilities).all()
    assert np.isclose(probabilities.sum(), 1.0)

    # Preserve the provenance byte check where the separate source checkout
    # exists (as in some developer workspaces); CI is self-contained without it.
    if original.is_file():
        assert original.read_bytes() == merged.read_bytes()


def test_streamlit_dataset_lab_renders_actual_research_data():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=30)
    app.switch_page("app_pages/dataset_lab.py").run()

    assert not app.exception
    assert "Dataset lab" in [item.value for item in app.title]
    assert "6,600" in [item.value for item in app.metric]
    assert any("synthetic" in item.value.lower() for item in app.warning)
