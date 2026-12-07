# Research dataset and model snapshots (v0.3)

This directory preserves the useful data-authoring and audit work from the cloned repository. The active product entry
point is the parent project's Streamlit app, its current LinearSVC artifacts, and its SAM API. The v0.3 research data
is displayed on the Dataset lab page, but it is not mixed into the default model's train, calibration, test, or live
prediction paths.

## What is included

- `data/processed`, `data/splits`, `data/templates`, and `data/raw`: the v0.3 synthetic dataset, its grouped
  question-level splits, and annotation templates.
- `scripts`, `docs`, and `reports`: deterministic generation/audit pipeline and its authored documentation/results.
- `artifacts/`: candidate baseline correctness/misconception models, diagnosis gate, and open-set report.
- `backend_reference/`: selected candidate inference/feedback source files retained for future comparison.

The dataset contains 6,600 procedurally synthetic records across four concepts, 160 questions, and 12 misconception
labels. All records remain pending human review. Synthetic examples are not classroom observations and cannot support
claims of real-student generalization.

The candidate joblib files were created with scikit-learn 1.9.1 according to their inference source, while the active
project remains pinned to scikit-learn 1.8.0 for its existing model. Do not load the candidate artifacts into the
active environment or production path. Candidate usage should be isolated in a separately pinned environment after
teacher review and a new question-held-out evaluation.

The root `pytest.ini` intentionally runs only the active merged application's `tests/`. The root app includes an
opt-in Gemini Research Lab that reuses the source Gemini semantic assessor against synthetic training-split questions.
Gemini remains separate from the active LinearSVC decision and mastery paths. Other copied research audit tests and
backend candidates remain source/reference material rather than alternate application entry points.
