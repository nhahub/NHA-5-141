# Diagnosis Gate — Fixed Candidate / Global Calibration

## Fixed candidate
- `linear_svc__question_answer__balanced`
- Calibrated with sigmoid/Platt calibration inside each training partition.
- One global threshold selected from pooled validation-template predictions.

## Results
- Global threshold: `0.96754219`
- Validation Macro-F1 after threshold: `1.0000`
- Test Macro-F1 after threshold: `0.9981`
- Test Accuracy after threshold: `0.9986`
- Test Balanced Accuracy after threshold: `0.9972`

## Limitations
- This run uses the same original outer test responses that were previously inspected; its test metrics are exploratory, not a fresh untouched final result.
- The fixed candidate was chosen after inspecting the five-fold validation comparison file; the global threshold is also selected on pooled validation rows, so validation metrics are selection-optimistic.
- Sigmoid calibration is trained only within each fold's training partition, but calibration quality should be checked on new independent responses.
- All source response text remains synthetic_procedural; this experiment does not establish real-student generalization.
- This script evaluates a fixed candidate and global threshold but does not save or promote a deployable production bundle.
