# Adaptive Tutor AI — Dataset v0.3.0

A reproducible, procedural synthetic dataset foundation for the Adaptive Tutor AI graduation project. This release rebuilds the dataset and authoring pipeline from the retained v0.2.0 project archive.

> **Release status: WARNING.** The automated acceptance suite passes, but all student responses are synthetic and pending human review. No educator/SME approval, real-student validation, or real-world generalization claim is made.

## Dataset at a glance

| Item | Actual count |
|---|---:|
| Concepts | 4 |
| Questions | 160 (40 per concept) |
| Misconception categories | 12 |
| Synthetic responses | 6,600 |
| Answer-assessment records | 6,600 |
| Diagnosis records | 4,800 |
| Specific misconception training records | 3,600 |
| Train / validation / unseen-question test | 4,620 / 990 / 990 |
| Balanced correctness train subset | 2,100 (420 per class) |

The five correctness counts are `correct=600`, `partially_correct=2,400`, `incorrect=2,400`, `insufficient_evidence=600`, and `off_topic=600`. Each of the 12 primary misconception labels has 300 records: 150 `incorrect` and 150 `partially_correct`.

## What changed in v0.3.0

- Re-authored the 160-question bank, with eight question types (20 each), and 10/20/10 Easy/Medium/Hard questions per concept.
- Rebuilt response authoring using curated, concept-specific content and a question-specific context for each prompt; no external LLM/API was used.
- Separated answer correctness from misconception diagnosis and retained unclassified errors and abstention cases.
- Reconstructed all three model inputs from canonical fields and verified exact equality on every row.
- Kept the same authoring-family pool across splits and correctness labels; no split-specific writing mode is used.
- Added near-duplicate checks across all 10,127,700 cross-split response pairs at a RapidFuzz ratio threshold of 90.
- Added answer-length-only shortcut testing, reproducibility checks, a 200-record stratified human-review sample, and independent QA scripts.
- Preserved the v0.2.0 source snapshot in `archive/pre_rebuild_v0.2.0_20261117/` before rebuilding.

## Core files

- `data/processed/responses_master.csv` — canonical 6,600-response table.
- `data/processed/questions.csv` — 160 authored questions and question-level reference answers/key points.
- `data/processed/misconceptions.csv` — 12-category taxonomy and evidence/boundary rules.
- `data/processed/answer_assessment.csv` — correctness task target.
- `data/processed/misconception_diagnosis.csv` — diagnosis/abstention task records.
- `data/processed/misconception_training.csv` — only the 3,600 specific-primary examples.
- `data/splits/train.csv`, `validation.csv`, `test_unseen_questions.csv` — grouped question splits.
- `data/splits/correctness_train_balanced.csv` — Train-only undersampled data, no duplicated rows.
- `data/templates/human_review_sample_200.csv` — stratified review queue, not annotated.
- `reports/DATASET_QA_REPORT_AR.md` and `reports/dataset_manifest.json` — generated QA and provenance outputs.

## Context-aware diagnosis benchmark

The research-only benchmark compares answer-only, question-plus-answer, and question/concept/answer inputs with Logistic Regression, LinearSVC, and Random Forest. Optional CNN and BiLSTM models can be included when TensorFlow is installed. It enforces the question-grouped partitions, uses one shared diagnosis-label set across train/validation/unseen-question test, fits vectorizers on train only, and reports exclusions and per-class metrics. Model comparison is based on validation Macro-F1; unseen-test metrics are held out and must not drive model selection.

From the repository root, run:

```powershell
python research_v0_3/scripts/benchmark_context_models.py
python -m pytest research_v0_3/tests/test_context_benchmark.py -q
```

See [`docs/CONTEXT_BENCHMARK.md`](docs/CONTEXT_BENCHMARK.md) for the protocol, outputs, run options, and interpretation limits. The dataset is procedural synthetic content pending human review; benchmark scores are not real-student or classroom evidence.

## Reproduce on Windows PowerShell

Use Python 3.10+ (the dependencies below were exercised in the build environment with Python 3.13). From the repository root:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

$Stage = Join-Path $PWD "staging\v0.3.0"
python scripts\generate_synthetic_dataset.py --seed 240517 --output-root $Stage

$Audits = @(
  "validate_dataset", "audit_question_alignment", "question_label_coverage",
  "audit_correctness_diagnosis_consistency", "audit_evidence_spans",
  "audit_duplicates", "audit_near_duplicates", "audit_split_leakage",
  "question_only_shortcut_check", "audit_length_shortcut", "audit_class_balance", "audit_question_quality",
  "audit_response_quality", "audit_language_quality", "audit_input_reconstruction"
)
foreach ($Audit in $Audits) {
  python "scripts\$Audit.py" --root $Stage
  if ($LASTEXITCODE -ne 0) { throw "Audit failed: $Audit" }
}
python scripts\check_reproducibility.py --root $Stage --seed 240517
if ($LASTEXITCODE -ne 0) { throw "Reproducibility check failed" }
python scripts\generate_dataset_report.py --root $Stage
if ($LASTEXITCODE -ne 0) { throw "Report generation failed" }

$env:ADAPTIVE_TUTOR_DATA_ROOT = $Stage
python -m pytest -q
$TestExit = $LASTEXITCODE
Remove-Item Env:\ADAPTIVE_TUTOR_DATA_ROOT
if ($TestExit -ne 0) { throw "Pytest failed" }
```

The audit scripts are independent entry points and can also be run individually with `--root`. The generation seed is fixed at `240517`. Data-file hashes, not report timestamps, are compared by the reproducibility audit.

## Important interpretation and use limits

1. The responses are synthetic, rule-composed educational examples—not submissions from students.
2. All generated answers and questions have pending reviewer status; the 200-record sample is blank for annotators.
3. The balanced correctness file is for training experiments only. Validation and test distributions remain untouched.
4. Test questions are unseen question IDs, but all records are synthetic and drawn from the same curated domain bank; this is not proof of generalization to new students or curricula.
5. The fixed label counts are an experimental design, not estimated classroom prevalence.
6. Reference URLs are recorded in `data/raw/data_sources.csv`. The pages were checked for access, but redistribution terms were not assessed and no third-party dataset content was incorporated.
7. No model training is included in this release.

See `docs/` for Arabic labeling, privacy, splitting, generation, data dictionary, source review, and human review instructions.

