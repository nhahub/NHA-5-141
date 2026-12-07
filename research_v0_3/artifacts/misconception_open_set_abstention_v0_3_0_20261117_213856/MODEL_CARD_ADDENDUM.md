# Misconception Open-Set Abstention — Evaluation Addendum

- Selected threshold: `0.6508670808898135`
- Validation constraints: `{"minimum_diagnosis_precision": 0.98, "minimum_unclassified_rejection_recall": 0.95, "minimum_known_selective_accuracy": 0.98, "minimum_known_exact_diagnosis_coverage": 0.8}`
- Validation included both diagnosed_single and unclassified_error records.
- Test is exploratory and was not used for threshold selection.
- Raw predict_proba maxima are not independently calibrated probabilities.
- No source data or model artifact was modified; no deployment bundle was saved.
