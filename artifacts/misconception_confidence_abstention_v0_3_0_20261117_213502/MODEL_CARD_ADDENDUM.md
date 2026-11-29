# Misconception Confidence Abstention — Evaluation Addendum

- Base model: logistic_regression (answer_only)
- Threshold: `0.46815970`
- Selection: maximize Validation coverage subject to selective accuracy >= 0.9800
- Score semantics: raw LogisticRegression `predict_proba`, not independently calibrated confidence.
- No model or source data was modified; no deployment artifact was saved.
- Existing test metrics are exploratory because this test split was previously inspected.
- Responses remain synthetic; real-student generalization is not established.
