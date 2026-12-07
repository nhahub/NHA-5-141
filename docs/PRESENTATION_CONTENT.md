# Graduation presentation content and evidence guide

This document is the source pack for the final academic presentation. It is based on the current repository code and checked-in artifacts, not on planned features.

## Project overview

**Title:** Adaptive Tutor AI: Confidence-Aware Misconception Diagnosis and Adaptive Practice

**Problem:** A binary right/wrong result can hide why a learner is confused and can give false certainty when a written response is ambiguous.

**Proposed contribution:** A local tutor prototype combines a text classifier with a confidence policy, teacher review, a small evidence-based learner model, and rule-based follow-up practice. The design exposes uncertainty instead of forcing every response into a diagnosis.

**Target users:** Students practicing machine-learning concepts and teachers reviewing uncertain responses and question drafts.

**Objectives:** Identify a likely label among the trained classes; provide static feedback when the decision is sufficiently confident; route uncertain responses to a teacher; preserve teacher feedback separately from model output; and choose a next activity using stored evidence.

**Evidence:** README.md, streamlit_app.py, app_pages/student.py, adaptive_engine.py, decision_layer.py, learner_store.py, adaptive_policy.py.

## System design and actual data flow

### Local student workflow

1. Student selects a bank question or writes a custom prompt and enters an answer.
2. A limited input guard catches explicit uncertainty and some out-of-domain text. It does not establish semantic relevance.
3. The saved calibrated LinearSVC pipeline receives answer text only.
4. The fixed confidence policy applies tau = 0.65 and returns accept_correct, misconception_hint, or needs_review.
5. The student attempt is stored in local SQLite. For needs_review, the model class is withheld from the student and a teacher-review record is created.
6. Automatic accepts and confident misconception hints create positive and negative mastery evidence respectively. Pending review creates no mastery evidence. A resolved teacher label contributes evidence.
7. The adaptive policy selects an activity from the current bank and incorporates prior evidence for the learner.

**Evidence:** app_pages/student.py; adaptive_engine.py; decision_layer.py; learner_store.py; adaptive_policy.py; tests/test_student_adaptive_flow.py; tests/test_demo_app.py.

### Teacher workflow

The teacher page shows offline metrics from saved artifacts and a local queue. A teacher must choose the final label; the model guess is not preselected. The chosen label and optional feedback are saved separately from the model prediction. The page is not authenticated, so it is demonstration-only.

**Evidence:** app_pages/teacher.py; review_store.py; tests/test_demo_app.py; tests/test_review_store.py.

### Research-only and optional paths

The Dataset Lab reads the independent v0.3 corpus and does not feed active predictions. The corpus is procedural synthetic data marked pending human review. The Gemini preview uses an explicit synthetic/anonymized opt-in and does not save a grade, learner attempt, or review. Bedrock question drafting is disabled unless enabled by an operator; structurally valid drafts remain pending until teacher approval. These providers have not been verified with live credentials in this deliverable.

AWS/SageMaker files are separate preparation artifacts. No AWS deployment or live endpoint is evidenced.

**Evidence:** app_pages/dataset_lab.py; app_pages/gemini_student.py; question_generation.py; question_validation.py; generated_question_store.py; AWS_INTEGRATION.md; AWS_SAGEMAKER_DEPLOYMENT.md.

## Models and data

### Active model

- Existing calibrated LinearSVC; current production artifact is results/calibrated_model.joblib.
- Text preprocessing is packaged with the serialized pipeline.
- Only student_answer text is used in the live prediction path.
- Decision threshold tau = 0.65 in results/threshold.json.
- No model replacement or retraining is implied by the research benchmark.

### Project data

The active dataset data/misconceptions.csv has 696 rows, 270 base_id groups, 8 concepts, 18 questions, and 10 labels. Its source categories are handwritten, generated_reviewed, and augmented. The repository's audit could not verify classroom provenance or independent human adjudication for all records; these are project-authored/curated examples, not verified real student responses.

The separate v0.3 research set contains 6,600 procedural synthetic responses, 160 questions, 4 concepts, and 12 misconception labels. All records are marked pending human review. It is excluded from active model training and production predictions.

**Evidence:** results/priority1/dataset_audit.json; results/priority1/dataset_taxonomy_audit.md; results/priority1/research_dataset_audit.json; research_v0_3/docs/DATASET_CARD.md; research_v0_3/reports/dataset_manifest.json.

### Grouped experiment design

- Fixed seed: 42.
- Group unit: base_id.
- StratifiedGroupKFold(5), with held-out fold sizes: train 417, validation 140, test 139.
- Candidate selection: validation macro-F1.
- Test set: reserved for final scoring, not model selection.
- Text vocabularies/vectorizers: fitted on training rows only.
- Standard benchmark: LinearSVC, Logistic Regression, Random Forest, CNN, BiLSTM across answer_only, question_answer, concept_answer, question_concept_answer.
- Unseen-question transfer: train on one question variant and test on unseen variants, separately by direction; base groups remain disjoint and exact-answer overlap was checked.
- Paired uncertainty: 1,000 base-group bootstrap resamples for selected comparisons. These intervals are conditional on one split and one fitted experiment; they are not repeated training uncertainty.

**Evidence:** results/priority1/experiment_config.json; results/priority1/contextual_benchmark.csv; results/priority1/unseen_question_benchmark.csv; results/priority1/paired_group_bootstrap_ci.csv; PRIORITY_1_FINAL_REPORT.md.

## Verified evaluation results

### Confidence policy on the saved test artifact

| Test measure | Baseline | Confidence policy |
|---|---:|---:|
| Automatic coverage | 100.0% | 62.6% |
| Sent to teacher review | 0.0% | 37.4% |
| False positives on correct answers | 25.0% | 3.3% |
| False negatives on misconception answers | 3.8% | 0.0% |
| Automatic error rate | 15.8% | 2.3% |

Coverage is the share of the 139 test answers receiving an automatic decision. The policy reduced measured automatic errors while withholding more cases for teacher review. These results are offline test results from controlled project data.

**Evidence:** results/decision_layer_test.csv; results/per_class_report_test.csv.

### Model comparison

The benchmark's validation-selected candidate was Logistic Regression with answer_only input: validation Macro-F1 0.853 and test Macro-F1 0.719. LinearSVC answer_only test Macro-F1 was 0.748. Random Forest question_answer had test Macro-F1 0.855, but validation Macro-F1 was 0.810, so it was not selected. Choosing it based on test score would leak test information into selection. The active application remains calibrated LinearSVC.

Some contextual results were higher than answer-only for a given architecture, but gains were inconsistent across architectures and inputs. The dataset also has a strong concept-to-label association, so models may exploit a shortcut rather than learn transferable reasoning. No result establishes generalization to real students.

| Candidate and input | Validation Macro-F1 | Test accuracy | Test Macro-F1 | Selection status |
|---|---:|---:|---:|---|
| LinearSVC, answer only | 0.821 | 0.763 | 0.748 | Research baseline |
| Logistic Regression, answer only | 0.853 | 0.734 | 0.719 | Selected by validation |
| Random Forest, question + answer | 0.810 | 0.813 | 0.855 | Not selected; test score is descriptive |
| CNN, answer only | 0.803 | 0.719 | 0.750 | Research candidate |
| BiLSTM, answer only | 0.454 | 0.540 | 0.526 | Research candidate |

The selected Logistic Regression candidate's test support was 8–9 examples per misconception class and 60 correct answers. Per-class estimates are noisy.

**Evidence:** results/priority1/contextual_benchmark.csv; results/priority1/per_class_evaluation.csv; results/priority1/experiment_config.json.

### Context ablation and unseen questions

Ablations include student answer alone, question+answer, concept+answer, and question+concept+answer. The test Macro-F1 differences are model-dependent; there is no consistent monotonic improvement from adding more context. Concept features can create a label shortcut because most misconception categories are tied to one concept in the active data.

The unseen-question transfer artifact includes both question directions with 9 questions per direction, 265 training rows, and 343 or 353 test rows depending on direction. Scores vary materially across models. This is a stress test over the same curated corpus, not an independent classroom validation.

**Evidence:** results/priority1/ablation_results.csv; results/priority1/unseen_question_benchmark.csv; results/priority1/unseen_question_summary.csv; results/priority1/dataset_taxonomy_audit.md.

## Confidence-aware outcomes

- **accept_correct:** calibrated top class is correct and score reaches the threshold.
- **misconception_hint:** calibrated top class is a trained misconception and score reaches the threshold.
- **needs_review:** otherwise. The predicted misconception is withheld from the student.

The threshold was selected on validation data under the recorded false-positive and false-negative constraints. Confidence is a model score, not a probability of learning or a grade. Withholding reduces automatic coverage and protects against some incorrect automatic labels in this offline evaluation.

**Evidence:** decision_layer.py; results/threshold.json; results/decision_layer_test.csv; tests/test_decision_layer.py.

## Adaptive learning mechanism

The learner store tracks evidence by concept. The rules are intentionally simple and explainable. Accepted correct predictions add positive evidence; confidently predicted misconception hints add negative evidence; uncertain pending reviews add no mastery evidence; a teacher's resolved label adds evidence based on that human label. Repeated matching misconceptions can trigger contrastive practice when an appropriate question exists. High mastery can suggest harder practice only when the question bank has teacher-reviewed difficulty values; current source questions have no such ratings.

**Verified sequence:** tests/test_student_adaptive_flow.py exercises two accepted responses that accumulate positive evidence, repeated KNN misconception hints that trigger contrastive practice, and a low-confidence response that leaves mastery unchanged and awaits review.

This is not a validated knowledge-tracing model, does not estimate causal learning gains, and has no classroom study.

## Question generation and answer review

Written and MCQ candidates pass deterministic JSON/schema, required-field, concept, question type, difficulty, duplicate, placeholder, answer-key, rubric, key-point, and source-answer checks. Optional semantic review can flag issues but cannot approve content. Valid drafts remain in a teacher queue, and approval requires a teacher verification action. MCQ key text is checked against the selected option. Invalid drafts are not saved to the approved bank.

**Evidence:** question_validation.py; question_generation.py; generated_question_store.py; tests/test_question_validation.py; tests/test_question_generation_workflow.py.

## Demonstration plan: 6–8 minutes

1. **Context, 30 seconds:** state that this is a local course-project demo using curated examples and no student login.
2. **Correct answer, 60 seconds:** in the Student dashboard's direct LinearSVC mode, choose a question and submit a concise correct answer. Show the model's automatic result and the recommended next activity. Use a reproducible test example only if its response remains a test fixture.
3. **Misconception, 60 seconds:** submit a known misconception answer. Explain that a static hint appears only when the model is confident enough.
4. **Uncertain response, 60 seconds:** submit an unsupported/unclear answer that is routed to review. Point out that no class diagnosis is exposed to the student and mastery is not updated while pending.
5. **Teacher decision, 90 seconds:** open the Teacher dashboard, choose a final label explicitly, add feedback, and save. Show that the human label is distinct from the model output.
6. **Adaptation, 60 seconds:** submit a follow-up for the same demo learner, then point out the evidence-based change in recommended activity when the scripted end-to-end test fixture is used. Do not claim the static source bank supports reviewed difficulty paths.
7. **Research evaluation, 90 seconds:** show the separate Dataset Lab and evaluation artifacts. State the 6,600-row corpus is synthetic and pending human review. Contrast coverage with reduced false positives.
8. **Close, 30 seconds:** state no live provider or AWS deployment is claimed.

**Reproducibility evidence:** tests/test_student_adaptive_flow.py and tests/test_demo_app.py use scripted models and temporary databases. The scripted examples verify the workflow logic, not the production classifier's expected result for every natural-language phrase.

## Limitations and ethical considerations

- No consented, independently verified real student response corpus is documented.
- Synthetic research responses are pending review and excluded from production.
- Small per-class held-out support makes metrics uncertain; results are conditional on one split and one model-selection run.
- Context features may encode concept-label shortcuts.
- The input guard is heuristic and cannot establish relevance or correctness.
- Mastery evidence and intervention rules are demonstration logic, not a validated pedagogical instrument.
- No authentication, identity binding, or school privacy review is present.
- Generated questions require teacher approval; automated structural checks do not guarantee pedagogical accuracy.
- Gemini/Bedrock integration and AWS/SageMaker deployment are not live-verified.
- No classroom efficacy, learning gain, latency, accessibility audit, or load-test claim is made.

## Source index

- Student and teacher application: app_pages/student.py, app_pages/teacher.py, app_pages/gemini_student.py.
- Runtime and policy: adaptive_engine.py, decision_layer.py, adaptive_policy.py, learner_store.py.
- Question authoring: question_generation.py, question_validation.py, question_bank.py.
- Evaluation methodology and results: PRIORITY_1_FINAL_REPORT.md, results/priority1/experiment_config.json, results/priority1/contextual_benchmark.csv.
- Dataset evidence: results/priority1/dataset_taxonomy_audit.md, results/priority1/dataset_audit.json, results/priority1/research_dataset_audit.json.
- Regression evidence: tests/test_student_adaptive_flow.py, tests/test_demo_app.py, tests/test_question_generation_workflow.py, tests/test_question_validation.py.
