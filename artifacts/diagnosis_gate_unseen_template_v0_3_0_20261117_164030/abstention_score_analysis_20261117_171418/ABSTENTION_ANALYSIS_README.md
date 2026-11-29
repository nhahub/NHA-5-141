# Diagnosis Gate — Validation-Selected Abstention Analysis

- Replays the exact unseen-template folds and reproduces the prior hard predictions before proceeding.
- Selects a per-fold threshold using validation scores only.
- Constraint: validation diagnosed_single recall >= 0.950.
- Objective: maximize validation unclassified_error recall under that constraint.
- LinearSVC decision margins are not calibrated probabilities.
- This is a secondary exploratory evaluation on a previously inspected test set; retain an independent external test for final claims.
