# Diagnosis Eligibility Gate — Unseen Template Evaluation

## Evaluation design
- Five deterministic folds: 6 training templates, 2 validation templates, 2 test templates per fold.
- Each template appears in test exactly once and validation exactly once.
- The template ID is used only to create groups, never as a model feature.
- The original train/validation/test roles are preserved; original test rows are not used for fitting or selection.
- Twelve candidates are compared on each fold's validation partition; one selected candidate is evaluated on that fold's test partition.
- No model is promoted or saved by this diagnostic.

## Pooled out-of-fold test results

- Test rows: 720
- Accuracy: 0.9097
- Macro-F1: 0.8614
- Balanced accuracy: 0.8194
- Mean fold Macro-F1: 0.8600
- Fold Macro-F1 standard deviation: 0.0329

## Review assumption and provenance
- User-directed approval assumption recorded: True
- Source review_status values preserved: {'pending_human_review': 6600}
- Response text provenance remains synthetic_procedural.

## Limitations
- This experiment evaluates diagnosed_single versus unclassified_error only, on incorrect/partially_correct responses.
- Template holdout covers the ten controlled template IDs in this synthetic dataset, not the full diversity of naturally written student answers.
- All response text remains synthetic_procedural; passing a dataset review assumption does not make these responses real-student samples.
- This diagnostic evaluates transfer across held-out template IDs while preserving the original question-based split roles.
- No single deployable model is selected or promoted by this multi-fold diagnostic.
