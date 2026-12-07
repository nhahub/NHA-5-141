# Context-aware diagnosis benchmark

This benchmark compares three text representations for the existing v0.3.0 research dataset:

- `answer_only`: `input_answer_only`
- `question_answer`: `input_question_answer`
- `question_concept_answer`: `input_question_concept_answer`

Each representation is evaluated with Logistic Regression, LinearSVC, and Random Forest. Optional CNN and BiLSTM experiments are available with `--include-dl` when TensorFlow is installed.

## Evaluation protocol

The benchmark uses the checked-in `train.csv`, `validation.csv`, and `test_unseen_questions.csv` partitions. The split was constructed by `question_id` (112/24/24 questions); the benchmark independently checks that question IDs do not overlap. It also checks synthetic `student_id` values for cross-split overlap when that column exists. These checks run before filtering so discarded rows cannot conceal partition leakage.

Only rows with `diagnosis_status=diagnosed_single` and a non-empty `primary_misconception_id` are diagnosis candidates. Candidate IDs are checked against the canonical v0.3 taxonomy in `data/processed/misconceptions.csv` (`misconception_id`); unknown IDs and placeholders are rejected before shared-label filtering, even if they appear in every split. The eligible evaluation classes are explicitly defined as the intersection of valid candidate labels present in all three splits. All splits are filtered to this same sorted label set. The JSON audit records raw rows, status counts, candidate label counts, eligible rows and per-class counts, plus excluded rows and labels for every split. Empty text in any required input on a candidate row is an error, not a silently dropped example. The `input_answer_only` field must match the trimmed `student_answer` text on every candidate row. The benchmark stops with a clear error if there are too few shared classes or insufficient examples per class.

Every sklearn pipeline fits its word/character TF-IDF vectorizers as part of `fit` on training text only. CNN/BiLSTM vocabulary adaptation also uses training text only. Validation metrics are available for model comparison; summary ordering uses validation Macro-F1 only. The unseen-question test is not used for fitting, tuning, ranking, or tie-breaking. Test metrics are reported as held-out evaluation for the configured candidates, and must not be used to select a model.

Accuracy, balanced accuracy, Macro-F1, and per-class precision/recall/F1/support use the same explicit eligible label order. DL label IDs use the same sorted mapping for train, validation, and test. The per-class artifact includes both validation and unseen-test metrics; the split audit separately records class coverage and exclusions.

## Run

From the repository root, with the project's Python dependencies installed:

```powershell
python research_v0_3/scripts/benchmark_context_models.py
```

Optional deep-learning comparison:

```powershell
python research_v0_3/scripts/benchmark_context_models.py --include-dl
```

Run the small benchmark unit tests:

```powershell
python -m pytest research_v0_3/tests/test_context_benchmark.py -q
```

Outputs go to the ignored directory `research_v0_3/staging/context_benchmark/` by default. The selected output directory must be empty. If it contains any files, the benchmark stops before loading data or fitting models, and leaves every existing file unchanged. An atomic `.benchmark.lock` reservation allows only one run to write to a directory at a time; a competing run fails before writing. The reservation is removed on normal exit. A forcibly terminated process can leave the lock marker behind; after confirming no benchmark process is active, remove only that marker or use a different output directory. Use a new, empty `--output-dir` for each run; do not remove prior results unless you have separately preserved them. The benchmark writes `context_benchmark.json`, `context_benchmark_summary.csv`, `context_benchmark_per_class.csv`, and `context_benchmark_split_audit.json`, plus fitted research-only model files. Use `--data-dir` and `--output-dir` to select other locations.

## Dataset status and interpretation

The checked-in v0.3.0 dataset has 6,600 procedural synthetic responses and is pending human review. It is not real student data, and no teacher/SME approval or annotator agreement is established. The train/validation/unseen-question files contain 4,620/990/990 total records respectively, including records that are not diagnosis candidates. In the checked-in splits, the diagnosis task has 2,520/540/540 `diagnosed_single` candidates across 12 labels (210/45/45 per label); the other rows are excluded by diagnosis status or missing diagnosis label. The benchmark audit is authoritative for each run and records the exact counts and exclusions.

Unseen-question performance on this synthetic dataset does not establish transfer to real students, different curricula, schools, or naturally occurring misconceptions. Fixed label balance is an experimental design choice, not classroom prevalence. Human review and a separately governed, consented real-response evaluation are still needed before educational use.

## Executed local run (2026-12-06)

The benchmark was run on the checked-in splits with Python 3.12.7, scikit-learn 1.5.1, and TensorFlow 2.21.0 (CPU). It produced 9 ML and 6 DL evaluations. Macro-F1 results were:

| Input representation | Model | Validation Macro-F1 | Unseen-question Macro-F1 |
|---|---|---:|---:|
| answer_only | LinearSVC | 1.0000 | 1.0000 |
| answer_only | Logistic Regression | 1.0000 | 1.0000 |
| answer_only | Random Forest | 0.9927 | 0.9944 |
| answer_only | CNN | 0.9559 | 0.9690 |
| answer_only | BiLSTM | 0.9811 | 0.9631 |
| question_answer | LinearSVC | 1.0000 | 1.0000 |
| question_answer | Logistic Regression | 1.0000 | 1.0000 |
| question_answer | Random Forest | 0.9981 | 0.9871 |
| question_answer | CNN | 0.9725 | 0.9963 |
| question_answer | BiLSTM | 0.9832 | 0.9517 |
| question_concept_answer | LinearSVC | 1.0000 | 1.0000 |
| question_concept_answer | Logistic Regression | 1.0000 | 1.0000 |
| question_concept_answer | Random Forest | 0.9981 | 0.9853 |
| question_concept_answer | CNN | 0.9890 | 0.9726 |
| question_concept_answer | BiLSTM | 0.9852 | 0.9737 |

In this run, adding question/concept context did not improve the LinearSVC or Logistic Regression scores over answer-only; all three are already at the metric ceiling. Other models move in both directions between representations. These near-ceiling results likely reflect the procedural, repeated-label cues in this synthetic corpus and are inconclusive about real learner answers. They must not be read as classroom accuracy or as evidence that a contextual model is better. The recorded results/artifacts are local under ignored `staging/context_benchmark/` and `staging/context_benchmark_with_dl/`; this documentation reports the observed run, while reruns should use the generated JSON as their source of truth.

