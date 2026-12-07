# Diagnosis Eligibility Gate — Candidate Model Card

## Status
Candidate bundle built successfully. **Not production approved.**

## Fixed model
- Candidate: `linear_svc__question_answer__balanced`
- Estimator: LinearSVC
- Input: question text + student answer
- Class weight: balanced
- Calibration: sigmoid (`CalibratedClassifierCV`, 5-fold CV internal to TRAIN)
- Global threshold: `0.967542188700`
- Decision: calibrated probability for `diagnosed_single` at or above threshold => `diagnosed_single`; otherwise `unclassified_error`.

## Data use
- Estimator and calibrator fit only on the original TRAIN split (3360 rows).
- VALIDATION (720 rows) and TEST (720 rows) were not used for fitting.
- The threshold was imported unchanged from the preceding pooled-validation calibration report.

## Diagnostics
- Validation Macro-F1: 1.000000
- Exploratory test Macro-F1: 0.998152
- Exploratory test Accuracy: 0.998611

## Required inputs
`question_text`, `student_answer`.

## Limitations
- The selected global threshold was chosen on pooled validation outputs in the preceding experiment; validation metrics here are not an independent estimate.
- The test responses have already been inspected in earlier project analyses; this test report is exploratory, not a fresh blind final test.
- All source responses are synthetic_procedural; results do not establish generalization to real student responses.
- A fresh independently collected and held-out evaluation set is required before claiming external validity or production readiness.
- Calibrated probabilities and the threshold may shift when the final model is trained on all TRAIN rows rather than outer-fold subsets; inspect these diagnostics and revalidate on new data.
