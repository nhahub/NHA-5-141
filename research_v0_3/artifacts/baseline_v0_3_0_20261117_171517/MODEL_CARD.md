# Adaptive Tutor AI — Baseline Model Card

- Dataset: `0.3.0`
- Run: `baseline_v0_3_0_20261117_171517`
- Data: synthetic procedural responses only
- Review: pending human review; taxonomy pending SME review
- Human validation: not performed
- Real-student generalization: not established

## Correctness model
- Model: `logistic_regression`
- Input: `answer_only`
- Training source: `train_full_unweighted`
- Train rows: 4620
- Validation macro-F1: 1.0000
- Unseen-question test macro-F1: 1.0000
- Unseen-question test accuracy: 1.0000

## Misconception model
- Model: `logistic_regression`
- Input: `answer_only`
- Train rows: 2520
- Validation macro-F1: 1.0000
- Unseen-question test macro-F1: 1.0000
- Unseen-question test accuracy: 1.0000

## Method and limitations
Candidate selection used validation macro-F1, with balanced accuracy and accuracy as tie-breakers. Test data were reserved for final evaluation after selection. The stored pipelines were fitted on training rows only. These results are prototype baselines on synthetic, procedurally composed responses; they do not demonstrate clinical/educational validity, human agreement, SME approval, or generalization to real learners.
