# Priority 2: data-quality and intake report

## Scope from the repository

The merged Priority 1 report identifies the next evidence gap: the active 696-row dataset is project-authored/curated rather than independently verified classroom responses; concept and misconception labels are strongly associated; and the separate 6,600-row research set is procedural synthetic data pending human review. The repository already had `intake_validator.py`, a teacher intake template, question-grouped holdout, privacy checks, and a dataset audit. This work extends that existing path instead of adding a second intake or audit system.

No source supplied with this task establishes access to consented, human-reviewed student responses. This change therefore improves the intake safeguards and reporting only. It adds no examples, invents no labels, and makes no claims that real student data has been validated.

## Changes

- Accepts `incorrect` and `uncertain` as teacher-only outcomes, while keeping both out of the model-class training candidate and question holdout. They are emitted to the separate `human_only_outcomes.csv` file.
- Keeps the existing question-ID-within-concept holdout rule for classifier labels and adds per-concept response/question counts, class coverage, holdout-only/train-only labels, and explicit warnings when the split cannot support a meaningful class or concept comparison.
- Retains pseudonymous reviewer IDs and review timestamps in prepared outputs. Reviewer IDs are restricted to short anonymous tokens; the existing response-ID, PII, duplicate, concept-label, answer-key, MCQ, and synthetic-source checks remain active.
- Records source counts and an explicit provenance boundary in the manifest. `source`, `reviewer`, and `reviewed_at` are user-supplied claims; code cannot establish classroom origin, consent, or reviewer identity.
- Refuses to overwrite existing generated outputs unless the caller explicitly passes `overwrite=True` or uses the CLI `--overwrite` flag.
- Leaves the production LinearSVC, threshold, source dataset, and all saved evaluation artifacts unchanged.

## Prepared files

`intake_validator.py input.csv` writes `train_candidate.csv` and `question_holdout.csv` for existing classifier classes, `human_only_outcomes.csv` for generic teacher outcomes, and `split_manifest.json` for the exact split counts and limitations. The output directory is ignored by Git. Use a fresh output directory for each intake version unless intentionally replacing outputs with `--overwrite`.

## Verification

Executed on this branch:

```text
C:\Users\ADMIN\anaconda3\python.exe -m pytest tests/test_intake_validator.py -q
  21 passed

C:\Users\ADMIN\anaconda3\python.exe verify_priority1_artifacts.py
  Verified 23 required artifacts; production and both sklearn research models loaded and predicted.
  Saved metrics, per-class reports, and confusion matrices matched saved prediction rows.

C:\Users\ADMIN\anaconda3\python.exe -m pytest -q
  Collection stopped with 1 error: boto3 is not installed in the available Anaconda environment.

GitHub Actions run #11 on commit 568357b5e535d3d44591fa111c15a1f41c8608a5
  Complete suite: 156 passed, 0 failed, 0 skipped in 5.48s.
  Priority 1 artifact verifier: success; 23 artifacts verified, production and both sklearn research models loaded and predicted.
  Saved metrics, per-class reports, and confusion matrices matched saved prediction rows.
  Workflow: https://github.com/basmalaazab/depi/actions/runs/47678420385
```

The local artifact verifier emitted scikit-learn `InconsistentVersionWarning` because this workstation's Anaconda environment has scikit-learn 1.5.1 while the serialized artifacts were written with 1.8.0. It did load and predict, but the local environment is not version-matched. The full suite and artifact verifier passed in GitHub Actions with the repository dependencies on Python 3.11.18.

## Limitations and next step

The validator cannot verify a respondent's age, student status, school, consent, or whether a teacher actually reviewed the answer. It detects only common direct identifiers and synthetic-source markers; it is not a complete privacy scanner. Question-held-out results can still have missing class support, which the manifest now reports rather than correcting by data leakage. `incorrect` and `uncertain` are not new classifier categories and must not be used to retrain the current classifier. A later data collection effort requires school-approved consent and privacy procedures, genuine teacher adjudication, and enough independent questions and response groups per concept and label before any model comparison or promotion.
