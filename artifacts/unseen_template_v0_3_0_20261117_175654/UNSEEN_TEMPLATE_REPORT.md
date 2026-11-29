# Unseen Template Generalization — Adaptive Tutor AI v0.3.0

**Status:** Diagnostic evaluation on synthetic, pending-review data only.

## Design
- Five rotating grouped folds.
- Each fold: 6 training templates, 2 validation templates, 2 test templates.
- Each template is test-only once and validation-only once across the experiment.
- Candidate selection uses validation macro-F1; test groups are not used for selection.
- Each fold preserves canonical split roles: original train rows only for fitting, validation rows only for selection, original unseen-question test rows only for final fold evaluation.
- The two test template IDs are excluded from training and validation for that fold; original test rows are never used for fitting.

## Pooled out-of-fold test results

| Task | OOF rows | Accuracy | Macro-F1 | Weighted-F1 | Balanced accuracy | Mean fold Macro-F1 |
|---|---:|---:|---:|---:|---:|---:|
| correctness | 990 | 0.9808 | 0.9734 | 0.9802 | 0.9611 | 0.9723 |
| misconception | 540 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

## Limitations
- All responses are synthetic and procedurally composed.
- All ten templates are controlled generation templates, not a sample of natural student writing styles.
- This is an unseen-template diagnostic and does not establish real-student generalization.
- Taxonomy and response labels remain pending human/SME review.
- The diagnostic uses only the original train/validation/test role assigned to each response; no original test response is used for training or model selection.
- Template holdout tests transfer across ten synthetic template IDs only; these templates are not a representative sample of natural student writing styles.
- Do not compare this metric as if it were identical to the original unseen-question test; it measures a different evaluation condition.

No model was saved or promoted by this diagnostic. Original baseline models and source data were not modified.
