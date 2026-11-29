# Dataset Card — Adaptive Tutor AI Synthetic Dataset v0.3.0

## Summary

A project-specific synthetic educational dataset for four introductory Machine Learning topics: Gradient Descent (`GD_01`), Overfitting/Underfitting and Generalization (`OG_01`), Regression/Classification and Logistic Regression decisions (`RC_01`), and Training/Validation/Test data (`TV_01`). It contains 160 authored English questions, 12 misconception categories, and 6,600 procedurally composed synthetic responses.

**Provenance:** `response_origin=synthetic_procedural`; `generator_model=not_applicable_rule_based`; `generation_method=curated_semantic_composition`; all responses are `pending_human_review`. No external LLM/API generation, real student data, teacher approval, or expert adjudication is claimed.

## Intended use

- Exercise data ingestion, schemas, input assembly, diagnostics, annotation tools, and reproducible pipelines.
- Conduct controlled, clearly labeled synthetic experiments on correctness and misconception tasks.
- Inspect the effect of answer-only versus question-conditioned input representations.
- Prepare human review and collect real responses only through an approved consent process.

## Out-of-scope use

- Educational grading, placement, student profiling, intervention decisions, or claims of classroom accuracy.
- Claims of real-student generalization, demographic validity, natural prevalence, or human-annotator agreement.
- Treating the fixed class balance as an estimate of real student error prevalence.

## Composition

- 4 concepts; 40 questions per concept (160 total).
- 8 question types, 20 questions per type overall.
- Per concept: 10 easy, 20 medium, 10 hard.
- 12 primary misconception classes; 300 primary examples each (150 incorrect and 150 partially correct).
- Correctness: 600 correct, 2,400 partially correct, 2,400 incorrect, 600 insufficient evidence, 600 off-topic.
- Train/validation/unseen-question test: 4,620 / 990 / 990 responses.
- Balanced correctness training subset: 2,100 Train-only unique responses (420 per class).

## Collection and generation

Questions, answer contexts, semantic claim variants, and response structures are curated in Python source modules. The pipeline assembles answers from controlled sentence-level components and records exact answer evidence spans. This is procedural synthetic content, not sampled student language or a learned generative model.

## Splitting and evaluation

Question-grouped split: 28/6/6 questions per concept. All responses for a question remain in one split. Student identifiers are synthetic and disjoint across splits. The question-only shortcut model uses question text alone and evaluates unseen question IDs; it is an audit, not evidence that the response model understands learners.

## Limitations and review status

All questions, taxonomy entries and responses remain pending instructor/SME/human review. The 200-record stratified reviewer sample is an unannotated queue. External links are references only; terms and redistribution permissions have not been assessed, and no third-party datasets were incorporated. See `DATA_LIMITATIONS_AR.md`, `SOURCE_REVIEW_AR.md`, and `HUMAN_REVIEW_GUIDE_AR.md`.
