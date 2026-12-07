# Changelog

## 0.3.0 — 2026-11-17

- Preserved the v0.2.0 repository snapshot in `archive/pre_rebuild_v0.2.0_20261117/` before rebuilding.
- Re-authored 160 question records (40 per concept) and made reference answers/key points question-specific.
- Rebuilt the procedural response authoring layer using concept-specific misconception claims, partial-correct evidence, question contexts, and shared style families.
- Generated 6,600 unique synthetic responses with the specified correctness and diagnosis counts.
- Rebuilt three exact model-input representations from canonical source columns.
- Kept question-level grouped 28/6/6 splits and disjoint synthetic student IDs.
- Rebuilt answer assessment, misconception diagnosis, misconception training, and train-only balanced correctness datasets.
- Added 15 standalone automated audit entry points plus a fixed-seed reproducibility check; the report aggregator summarizes 16 independently recorded PASS checks.
- Added question-only and answer-length-only shortcut baselines on held-out questions, plus mechanical punctuation/spacing, sentence-case, and exact input-reconstruction checks.
- Fixed a sentence-composition defect that could append a lowercase fragment after a full stop; regenerated the complete dataset and reran the affected audits.
- Added Arabic source review, dataset card, data dictionary, and human-review guidance.
- No LLM/API generation or model training was performed.
- Human/SME review remains pending; release remains `WARNING` despite automated checks passing.

## 0.2.0 — 2026-11-17 (archived)

- Original project version retained in `archive/pre_rebuild_v0.2.0_20261117/` and source ZIP retained in the project archive.

## Historical versions

- Starter v0.1 and v1.2 reference snapshots remain under `archive/` and were not used as active data sources for v0.3.0.
