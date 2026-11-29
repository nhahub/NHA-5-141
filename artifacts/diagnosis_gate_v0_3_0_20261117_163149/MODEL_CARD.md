# Diagnosis Eligibility Gate — Adaptive Tutor AI v0.3.0

- Selected model: `linear_svc`
- Input variant: `answer_only`
- Class weight: `balanced`
- Training rows: 3360
- Validation rows: 720
- Test rows: 720
- Validation Macro-F1: 1.0000
- Test Macro-F1: 1.0000
- Test Accuracy: 1.0000

## Intended use

This binary gate distinguishes `diagnosed_single` from `unclassified_error` only, after the correctness model has routed an answer to the incorrect/partially-correct branch. It must not be used to decide whether `correct`, `insufficient_evidence`, or `off_topic` responses are diagnosis-eligible.

## Method

Six candidates were evaluated using three input variants, two classifiers, and two class-weight settings. Candidates were fitted on `train` only and selected by validation Macro-F1. The selected pipeline was evaluated once on the original unseen-question test split. No test rows were used in candidate selection.

## Limitations

All responses and labels are synthetic and pending human review. Taxonomy review remains pending SME approval. These metrics do not establish generalization to real students.
