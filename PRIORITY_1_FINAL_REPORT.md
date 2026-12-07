# Priority 1: implementation and validation report

**Branch:** `priority-1-context-validation`

**Dataset used for new experiments:** `data/misconceptions.csv` only

**Production model:** unchanged LinearSVC and existing decision policy

**Run date:** 2026-12-06

## Executive result

The requested context ablation and dataset audit ran to completion, and the full test suite passes. Context can improve held-out scores for some model/feature combinations, but the results are inconsistent across architectures and do not establish that context will improve real student diagnosis. The highest validation Macro-F1 among all 20 candidates was Logistic Regression with answer-only input (0.853); its held-out test Macro-F1 was 0.719. LinearSVC answer-only test Macro-F1 was 0.748. The paired group-bootstrap interval for the selected Logistic Regression versus LinearSVC test difference includes zero. No new candidate was promoted.

The strongest single test score was Random Forest with question+answer input (test Macro-F1 0.855), but its validation Macro-F1 was 0.810, below the validation-selected Logistic Regression answer-only candidate. Picking that forest because of its test score would misuse the holdout. The active data also has a strong concept-to-label association, so context gains—especially concept features—may reflect dataset shortcuts. Results are offline project-data results, not classroom or student-learning accuracy.

## Implementation

- Added a shared, reproducible benchmark for LinearSVC, Logistic Regression, Random Forest, CNN, and BiLSTM across answer-only, question+answer, concept+answer, and question+concept+answer inputs.
- Added group-aware train/validation/test partitioning by `base_id`, training-only text vocabulary fitting, validation-only candidate selection, balanced class weights, fixed seeds, per-class metrics, confusion matrices, predictions, training time, and model-size estimates.
- Added q1→q2 and q2→q1 unseen-question transfer experiments with `base_id` separation and exact-answer overlap assertions, plus 1,000 paired base-group bootstrap resamples for test Macro-F1 differences.
- Added active-dataset and separate research-dataset audits and generated artifacts under `results/priority1/`.
- Added opt-in Bedrock question drafting to the Teacher dashboard. The workflow applies deterministic structural/reference checks, records semantic-check status, queues drafts as pending, and requires teacher approval before adding to reviewed Question Bank metadata.
- Extended tests for missing context, generated-payload validation, queueing, teacher approval, MCQ answer-key preservation, and Teacher dashboard behavior.

## Newly executed benchmark

The experiment used `StratifiedGroupKFold(5, shuffle=True, random_state=42)` folds 0/1/rest for test/validation/train: 139/140/417 rows. All `base_id` groups are disjoint. Every model used the same rows, label map, and four ablations. Classical text vectorizers were inside training pipelines; neural `TextVectorization` adapted on training rows only. CNN and BiLSTM used balanced class weights and early stopping on validation loss. The benchmark included 20 standard model/feature candidates and completed in **237.97 seconds** on this Windows CPU environment.

| Model | Input | Validation Macro-F1 | Test Accuracy | Test Macro-F1 | Test Weighted-F1 | Fit time (s) |
|---|---|---:|---:|---:|---:|---:|
| LinearSVC | Answer | 0.821 | 0.763 | 0.748 | 0.755 | 0.093 |
| LinearSVC | Question + answer | 0.816 | 0.712 | 0.784 | 0.684 | 0.170 |
| LinearSVC | Concept + answer | 0.850 | 0.799 | 0.843 | 0.796 | 0.127 |
| LinearSVC | Question + concept + answer | 0.793 | 0.712 | 0.784 | 0.684 | 0.151 |
| Logistic Regression | Answer | **0.853** | 0.734 | 0.719 | 0.720 | 0.184 |
| Logistic Regression | Question + answer | 0.773 | 0.691 | 0.770 | 0.650 | 0.245 |
| Logistic Regression | Concept + answer | 0.828 | 0.799 | 0.845 | 0.795 | 0.234 |
| Logistic Regression | Question + concept + answer | 0.750 | 0.691 | 0.770 | 0.650 | 0.262 |
| Random Forest | Answer | 0.749 | 0.705 | 0.658 | 0.682 | 0.356 |
| Random Forest | Question + answer | 0.810 | 0.813 | **0.855** | 0.809 | 0.369 |
| Random Forest | Concept + answer | 0.746 | 0.806 | 0.814 | 0.804 | 0.508 |
| Random Forest | Question + concept + answer | 0.781 | 0.806 | 0.849 | 0.802 | 0.492 |
| CNN | Answer | 0.803 | 0.719 | 0.750 | 0.710 | 5.199 |
| CNN | Question + answer | 0.764 | 0.647 | 0.727 | 0.573 | 4.841 |
| CNN | Concept + answer | 0.738 | 0.727 | 0.789 | 0.703 | 3.695 |
| CNN | Question + concept + answer | 0.783 | 0.647 | 0.730 | 0.582 | 3.834 |
| BiLSTM | Answer | 0.454 | 0.540 | 0.526 | 0.532 | 9.928 |
| BiLSTM | Question + answer | 0.789 | 0.626 | 0.686 | 0.598 | 10.222 |
| BiLSTM | Concept + answer | 0.592 | 0.676 | 0.648 | 0.648 | 9.935 |
| BiLSTM | Question + concept + answer | 0.674 | 0.619 | 0.659 | 0.590 | 9.127 |

Scores are from one fixed group split. Fit time is one observed run and is hardware-dependent. `results/priority1/contextual_benchmark.csv` includes validation/test precision and recall, complexity estimates, and all listed scores. For each linear model the complexity estimate is the learned coefficient/intercept count (70,500–75,800 parameters depending on input); forests report total tree nodes (34,872–41,098); CNN has 345,994 parameters and BiLSTM 387,338.

### Feature ablations and uncertainty

`results/priority1/ablation_results.csv` reports all within-model deltas. Selected examples from the paired 1,000-resample bootstrap over test `base_id` groups:

| Comparison against answer-only, same model | Test Macro-F1 delta | 95% group-bootstrap interval |
|---|---:|---:|
| LinearSVC: question+answer | +0.036 | [-0.097, +0.179] |
| LinearSVC: concept+answer | +0.095 | [-0.034, +0.232] |
| Logistic Regression: question+answer | +0.051 | [-0.088, +0.179] |
| Logistic Regression: concept+answer | +0.126 | [+0.007, +0.256] |
| Random Forest: question+answer | +0.197 | [+0.054, +0.344] |
| Random Forest: question+concept+answer | +0.190 | [+0.037, +0.325] |
| CNN: question+answer | -0.023 | [-0.131, +0.128] |
| BiLSTM: question+answer | +0.160 | [+0.001, +0.313] |

These are descriptive intervals conditional on this one training/split/model run, not repeated-training uncertainty or correction for trying many candidates. Several intervals include zero, and the concept-label shortcut means even positive intervals should not be read as evidence of a robust real-world gain. Inputs do not combine monotonically: adding both question and concept sometimes scores below either alone.

### Selected candidate class metrics

Validation selected Logistic Regression + answer-only. Its held-out test per-class values are shown below; each misconception class has only 8–9 test samples, so estimates are noisy.

| Label | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| backprop_vs_forward | 0.556 | 0.625 | 0.588 | 8 |
| complexity_vs_generalization | 0.900 | 1.000 | 0.947 | 9 |
| conv_vs_pool | 0.636 | 0.778 | 0.700 | 9 |
| correct | 0.759 | 0.683 | 0.719 | 60 |
| k_effect_knn | 1.000 | 0.333 | 0.500 | 9 |
| learning_rate_gd | 1.000 | 0.333 | 0.500 | 9 |
| loss_vs_accuracy | 0.692 | 1.000 | 0.818 | 9 |
| margin_vs_memorization | 0.750 | 1.000 | 0.857 | 9 |
| pooling_function_confusion | 0.700 | 0.875 | 0.778 | 8 |
| regression_vs_classification | 0.643 | 1.000 | 0.783 | 9 |

The full confusion matrices for all 20 candidates and the unseen-question runs are in `results/priority1/confusion_matrices.csv`; row-level predictions are saved separately. The validation-selected Logistic Regression versus answer-only LinearSVC test Macro-F1 delta is -0.029 (95% group-bootstrap interval [-0.093, +0.025]), which is inconclusive. This is not a controlled production-model comparison because the existing production artifact has its own training/calibration history; it is a fresh same-protocol candidate benchmark.

## Unseen-question evaluation

For transfer in each direction, all q1 (or q2) question IDs and their base groups are used as training candidates and the opposite suffix is held out. Each direction has 9 held-out question IDs; the test sides contain 353 and 343 rows and 135 distinct base groups each. The implementation asserts no question IDs, base groups, or exact answer strings cross each direction. Inner group folds select training rows; the unseen target questions are never used for fitting or model selection.

| Model, answer-only input | q1→q2 Accuracy / Macro-F1 | q2→q1 Accuracy / Macro-F1 | Mean Accuracy / Macro-F1 |
|---|---:|---:|---:|
| LinearSVC | 0.739 / 0.697 | 0.776 / 0.740 | 0.757 / 0.718 |
| Logistic Regression | 0.731 / 0.687 | 0.732 / 0.681 | 0.731 / 0.684 |
| Random Forest | 0.649 / 0.586 | 0.621 / 0.568 | 0.635 / 0.577 |
| CNN | 0.660 / 0.644 | 0.621 / 0.513 | 0.641 / 0.578 |
| BiLSTM | 0.377 / 0.365 | 0.516 / 0.436 | 0.446 / 0.401 |

Question+answer, concept+answer, and combined results for all models and directions are in `unseen_question_benchmark.csv`. These variants were run, but the table focuses on answer-only for readability. No cross-question exact-answer matches were found in the active data audit, and the experiment also verified zero train/test exact-answer overlap. This is a controlled transfer check on a small authored dataset; it does not establish transfer to future teacher-written questions.

## Historical results kept separate

The repository's earlier checked-in answer-only benchmark in `results/ml_benchmark.csv` / `results/dl_benchmark.csv` reports LinearSVC Test Macro-F1 0.849, Logistic Regression 0.837, Random Forest 0.750, CNN 0.776, and BiLSTM 0.599. Those are prior artifacts from a different run/split and are **not** the newly executed benchmark above. The fresh same-split benchmark yielded LinearSVC answer-only Test Macro-F1 0.748. Do not compare those values as if they came from one experiment. The checked-in contextual-script outputs under `results/contextual/` are also preserved separately from the new unified 20-candidate run.

## Dataset and taxonomy audit

The active dataset audit found:

- 696 rows, 270 `base_id` groups, 8 concepts, 18 question IDs, 10 labels.
- No missing required values, exact duplicate rows, repeated `(question_id, answer)` rows, exact answers reused across questions, duplicate prompt/question ID inconsistencies, same question-answer conflicting labels, multiple answer keys for a question ID, label/concept mapping errors, or cross-question character-TFIDF pairs at cosine similarity ≥0.90.
- Source counts: `handwritten` 162 rows/162 groups; `generated_reviewed` 108/108; `augmented` 426/162. Inspection of `build_dataset.py` shows authored answer templates and style augmentation. The source values alone do not prove actual classroom collection or independent human review. Therefore, these are project-authored/curated examples, not verified real student responses.
- Every non-correct class has 41–46 rows but only 18 base groups; many rows are related augmentation. The `correct` class has 299 rows/108 groups. Evaluation groups related variants together, but the effective independent sample size remains much smaller than the row count.
- CNN has 4 questions, 60 base groups, and two misconception labels. Each of the other 7 concepts has 2 questions, 30 groups, and just one misconception label plus `correct`. As a result, concept nearly determines the misconception label for most concepts. This is a material shortcut risk for any model receiving concept.
- `pooling_function_confusion` vs `conv_vs_pool` need an explicit teacher adjudication rule: pooling purpose/spatial downsampling versus comparison with learnable convolution filters. No label was added or automatically changed. The taxonomy template has 8 pending SME review rows and 0 fully defined/source/reviewer-attributed proposals.

The separate `research_v0_3` audit found 6,600 records, 4 concepts, 160 questions, 12 labels, and 3,000 blank primary misconception IDs. All 6,600 records are marked `synthetic_procedural` and `pending_human_review`; the train/validation/unseen-question split is 4,620/990/990 with zero question, student ID, or exact-answer cross-split overlap in the audited fields. This corpus was **not** used for training, selection, or evaluation.

Audit outputs: `dataset_audit.json`, `research_dataset_audit.json`, `active_label_distribution.csv`, `active_concept_coverage.csv`, `active_label_by_concept.csv`, `active_label_by_source.csv`, `active_near_duplicate_pairs.csv`, and `dataset_taxonomy_audit.md`.

## Generated-question workflow

The teacher UI can optionally ask Bedrock to draft MCQ or written questions. It is disabled unless `ADAPTIVE_TUTOR_ENABLE_BEDROCK_QUESTION_GENERATION=true` and a `ADAPTIVE_TUTOR_BEDROCK_MODEL_ID` plus AWS Bedrock access are configured. Output must be valid JSON with a strict schema, a known concept, source answer matching the current bank, supported key points, valid difficulty, rubric coverage, and non-duplicate/non-placeholder prompt. MCQ requires distinct non-empty options and a matching single answer key; written questions require expected answer and rubric/key points. Semantic checks are an additional signal, never sole authority. Structurally valid drafts are still `pending_teacher_review`; the teacher approves or rejects with a reviewer identity. Unavailable semantic review stays pending. Only approved metadata can load into the Question Bank.

The generation→validation→storage→teacher approval→Question Bank workflow and both written/MCQ cases are covered by fake-provider integration tests. A real Bedrock call was not run because this environment did not have configured credentials/model access; model-generated semantic behavior has therefore not been validated against a live service.

## Tests and commands actually run

On this branch:

```text
python priority1_dataset_audit.py  -> completed; report shows 696 active rows and 6,600 separate synthetic pending-review rows
python priority1_experiments.py    -> completed; 20 candidates, 237.97 seconds, artifacts written
python -m pytest -q                -> 151 passed in 17.42s
git diff --check                   -> completed without whitespace errors
```

The project test suite includes the existing student/teacher workflow coverage and the added context, validation, and generated-question integration tests. Full output is available by rerunning the commands above.

## Limitations and next work

1. Obtain teacher-reviewed, consented, anonymized responses across multiple questions per concept; current labels and source provenance are not independently verified student evidence.
2. Correct concept/class confounding by adding several misconception labels per concept and multiple genuinely distinct questions, then re-evaluate on later teacher-authored questions and independent student groups.
3. Repeat group-aware training across several seeds/splits and, if possible, compare paired candidate predictions using independent cohorts. Current confidence intervals resample test base groups but do not include retraining variance or account for selecting among 20 candidates.
4. Before any production model change, test calibration, abstention/review behavior, false accept/false hint rates, and app inference compatibility on human-reviewed data. The production LinearSVC remains unchanged.
5. Real Bedrock draft generation was not tested. Check AWS permissions, model availability, content safety, failure logging, and teacher review operation in a non-student environment before enabling it.
6. The generated-question approval flow writes local teacher-reviewed metadata and is a demo workflow; it is not authenticated for multi-teacher production use.

## Files / artifacts

Implementation files are `context_features.py`, `priority1_experiments.py`, `priority1_dataset_audit.py`, `experiment_utils.py`, `question_validation.py`, `question_generation.py`, `generated_question_store.py`, `verify_priority1_artifacts.py`, `demo_support.py`, `app_pages/teacher.py`, `.github/workflows/priority1-ci.yml`, and `.gitignore`. Tests are in `tests/test_context_features.py`, `tests/test_contextual_training.py`, `tests/test_question_validation.py`, `tests/test_question_generation_workflow.py`, and `tests/test_demo_app.py`. `README.md` and `PRIORITY_1_IMPLEMENTATION.md` document usage and boundaries. Machine-readable reports, predictions, model candidate, configs, and audit outputs are in `results/priority1/`.

## Final engineering verification

Run after the Priority 1 implementation and regression fixes:

```text
python -m pytest -q                  -> final rerun: 152 passed, 0 failed, 0 skipped (28.10s)
python verify_priority1_artifacts.py -> 23 required artifacts present/non-empty; production and both sklearn research models load and predict; saved metrics/per-class reports/confusion matrices match predictions
PyYAML parsed .github/workflows/priority1-ci.yml successfully
git diff --check                     -> no whitespace errors
```

The verification found a real defect in the older `train_contextual.py`: unseen-question evaluation reused and refit the same classifier instance held by the selected contextual pipeline. The saved vectorizer then produced 7,579 features while its saved LinearSVC expected 6,416, so the candidate loaded but could not predict. The transfer path now clones the classifier before fitting. I deliberately reran `python train_contextual.py`; the benchmark, per-class, and confusion-matrix metrics stayed unchanged, the selected candidate can now predict, and `results/contextual/run_metadata.json` records the artifact-integrity correction. Added `tests/test_contextual_training.py` to guard against this mutation bug and `verify_priority1_artifacts.py` to verify model loading/prediction and metric consistency.

### Follow-up CI failure and fix

The first GitHub Actions run on this branch failed in `tests/test_merged_dataset_lab.py::test_existing_model_artifact_bytes_match_the_original_project`: it required `../adaptive_tutor_final/results/calibrated_model.joblib`, an unrelated sibling checkout that GitHub Actions does not create. The test is now self-contained and still performs a meaningful production-model check: it requires the current repository's `results/calibrated_model.joblib`, loads it, runs `predict` and `predict_proba` on a non-empty answer from the active project dataset, and validates the returned label and finite normalized probability vector. If the original sibling checkout exists locally, it additionally retains the byte-for-byte comparison. No test was deleted or unconditionally skipped; the production model was not changed.

After this fix, `python -m pytest tests/test_merged_dataset_lab.py -q` passed **3 tests**, and the full `python -m pytest -q` suite passed **152 tests, 0 failed, 0 skipped** in 28.10 seconds. `python verify_priority1_artifacts.py` verified **23 required artifacts**, including loading and predicting with the production calibrated model and both research candidates; it also confirmed primary and unseen-question metrics and confusion matrices match saved prediction rows. GitHub Actions run [#5](https://github.com/basmalaazab/depi/actions/runs/47663458579), on commit `af74e6c25180a7d083614133467577d8e04c4e17`, completed with **success**. Its `test-and-verify` job passed dependency installation, the complete test suite, and artifact verification. The workflow is configured at `.github/workflows/priority1-ci.yml` for pull requests to `main` and pushes to `priority-1-context-validation`.

The production LinearSVC and decision policy were not replaced. The 6,600 synthetic `research_v0_3` rows were excluded from training and evaluation. No live Bedrock request was run, so its real-service behavior remains unverified. The experiment and dataset limitations above still apply.

The repository's PR description could not be edited from this environment: Git push access was available, but no authenticated GitHub PR-editing tool or GitHub CLI was installed. PR #1 therefore still needs its description reconciled before merge; the implementation and verification summary in this report is ready to copy into it. No merge was performed.
