# Priority 1 implementation and experiment record

This branch adds a reproducible context ablation benchmark, dataset/taxonomy audit, and opt-in Bedrock question drafting with deterministic validation and teacher approval. It does **not** replace the production LinearSVC or its decision policy.

For full findings and the distinction between historical and newly run metrics, see [PRIORITY_1_FINAL_REPORT.md](PRIORITY_1_FINAL_REPORT.md).

## Reproduce

From the repository root, with dependencies from `requirements.txt` and `requirements-dl.txt` installed:

```powershell
python priority1_dataset_audit.py
python priority1_experiments.py
python -m pytest -q
```

The experiment uses seed 42 and one shared `base_id`-grouped 60/20/20 train/validation/test partition (417/140/139 rows) across all five models and four feature ablations. Classical pipelines fit vocabulary/features on training rows only. CNN and BiLSTM adapt their text vocabulary on training rows only, use balanced class weights, and stop on validation loss. Validation Macro-F1 selects candidate model/input; test metrics do not select a model. A second q1-to-q2 and q2-to-q1 experiment holds entire question IDs and `base_id` groups out of training and checks exact answer overlap.

The current executed artifacts are under `results/priority1/`: model benchmark CSVs, per-class metrics, confusion matrices, predictions, unseen-question predictions/metrics, paired group-bootstrap intervals, selected sklearn candidate, and experiment config. The selected candidate artifact is research-only. Historical checked-in benchmark tables and separate `results/contextual/` training-script outputs are not merged into this experiment.

## Dataset and label boundaries

`data/misconceptions.csv` has 696 project-authored/curated rows across 270 `base_id` groups, 8 concepts, 18 questions, and 10 labels. It is not verified classroom response data. `research_v0_3` has 6,600 procedural synthetic records; every row is marked `pending_human_review`, and it is excluded from experiments. No new misconception labels are proposed. The 8-row taxonomy review template remains pending SME input.

## Question generation boundary

Bedrock generation is opt-in and creates drafts only. Deterministic schema, reference-answer, key-point, rubric, difficulty, duplicate, and MCQ checks run before a valid draft enters the local teacher queue. Semantic Bedrock checks are supplementary; unavailable or negative semantic checks never auto-approve. A teacher revalidates and approves each draft before reviewed metadata can load into the Question Bank. No live Bedrock request was executed for this report.

## Safety boundary

Offline metrics on these project examples are not evidence of student learning or classroom accuracy. The contextual candidates remain research artifacts. Production inference remains the current LinearSVC until a separate review confirms suitable real, reviewed data, calibration, abstention behavior, and safety outcomes.
