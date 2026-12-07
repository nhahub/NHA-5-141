# Adaptive Tutor AI

Adaptive Tutor AI is a local learning prototype for machine-learning concepts. It classifies written answers with a calibrated LinearSVC model, withholds low-confidence diagnoses for teacher review, and selects follow-up practice from recorded learning evidence.

> **Status:** The Streamlit application, local SQLite workflows, offline model artifacts, and automated tests are available. The AWS/SageMaker files are deployment scaffolding only. No AWS stack, SageMaker endpoint, Gemini request, or Bedrock request is claimed as live-verified here.

## Contents

- [What the application does](#what-the-application-does)
- [Problem and motivation](#problem-and-motivation)
- [How a student answer is handled](#how-a-student-answer-is-handled)
- [System architecture](#system-architecture)
- [Technology stack](#technology-stack)
- [Models and evaluation](#models-and-evaluation)
- [Dataset](#dataset)
- [Question generation and review](#question-generation-and-review)
- [Run locally](#run-locally)
- [Optional integrations](#optional-integrations)
- [Future improvements](#future-improvements)
- [Limitations and deployment status](#limitations-and-deployment-status)
- [Project structure](#project-structure)
- [Final project deliverables](#final-project-deliverables)
- [Acknowledgments and licensing](#acknowledgments-and-licensing)

## What the application does

- **Student dashboard:** choose a bank question or enter a prompt, submit a written answer, receive a cautious decision and a next activity. An uncertain answer is not shown as a confirmed diagnosis.
- **Teacher dashboard:** review uncertain answers, select a human label, save feedback, inspect the offline evaluation summary, and optionally author questions for review.
- **Dataset lab:** inspect a separate procedural synthetic research corpus and its split, label, and provenance summaries. This corpus does not feed live student predictions.
- **Adaptive practice:** update a simple per-concept evidence score from accepted answers, confident misconception hints, and teacher labels. The explainable policy uses the current evidence and question bank to recommend practice.
- **Research checks:** an opt-in Gemini preview is separated from the normal saved student workflow. The direct LinearSVC mode uses local persistence and the teacher queue.

This is a course project demo, not an authenticated classroom service.

## Problem and motivation

A binary correct/incorrect score does not explain why a learner may be confused. Written responses can also be incomplete or ambiguous, so forcing every answer into a confident diagnosis can give misleading feedback. This prototype uses a confidence threshold and teacher review to make uncertainty visible, then uses recorded evidence to suggest another practice activity. Its evaluation is limited to project-authored/curated data; classroom effectiveness has not been established.

## How a student answer is handled

1. The student selects a bank question or enters a custom question and submits an answer.
2. The local input guard checks explicit uncertainty and a limited set of out-of-domain vocabulary signals. It does not prove that an answer addresses the question.
3. The saved calibrated LinearSVC pipeline receives the **answer text only**. Question-aware models remain research candidates and are not connected to production prediction.
4. The confidence decision layer uses the saved global threshold (0.65) and returns one of three outcomes:
   - accept_correct: confident prediction of the correct class;
   - misconception_hint: confident prediction of a listed misconception, with a static hint;
   - needs_review: the predicted class is withheld from the student and the answer enters the teacher queue.
5. Attempts are stored in local SQLite. Automatic accepts add positive mastery evidence; automatic misconception hints add negative evidence; pending review does not update mastery. A teacher label becomes evidence only after resolution.
6. The adaptive policy selects another activity from the available bank. It can target repeated misconceptions and use teacher-reviewed difficulty metadata when available. Existing prompts have no reviewed difficulty ratings, so the demo does not infer difficulty from question numbering.

The three-outcome policy, model, and threshold are kept as checked-in artifacts. Do not edit them independently of the documented evaluation process.

## System architecture

The diagram shows the implemented data flow. Dashed components are separate research or optional paths; AWS resources have not been deployed.

![Adaptive Tutor AI architecture](docs/architecture.svg)

~~~mermaid
flowchart LR
  subgraph Local[Local Streamlit application]
    S[Student dashboard] --> G[Input guard]
    G --> M[Calibrated LinearSVC<br/>answer text only]
    M --> D{Confidence decision<br/>threshold 0.65}
    D -->|accept_correct| L[SQLite learner history]
    D -->|misconception_hint| L
    D -->|needs_review; diagnosis withheld| R[SQLite teacher review queue]
    R --> T[Teacher label and feedback]
    T --> L
    L --> A[Adaptive policy]
    Q[Question Bank] --> A
    A --> N[Next activity shown to student]
    TUI[Teacher dashboard] --> R
    TUI --> E[Offline metrics artifacts]
  end
  subgraph Research[Separate research-only path]
    DL[Dataset Lab] --> SD[6,600 procedural synthetic records<br/>pending human review]
    SD --> B[Grouped ML/DL benchmarks]
    B -. not used by live prediction .-> M
    GS[Opt-in Gemini preview] -. no history or review writes .-> S
  end
  subgraph Optional[Optional / not live-verified]
    TUI --> BED[Bedrock draft generation]
    BED --> V[Structural checks and optional semantic review]
    V --> P[Pending teacher approval]
    P --> QR[Reviewed Question Bank]
    AW[AWS/SageMaker scaffolding] -. separate deployment path .-> API[API Gateway + Lambda + DynamoDB]
  end
~~~

A standalone scalable diagram is available at [docs/architecture.svg](docs/architecture.svg).

## Technology stack

- **Python 3.11** for the local application and model-serving scaffold.
- **Streamlit 1.57** for the Student, Teacher, and Dataset Lab interfaces.
- **scikit-learn 1.8** for the saved calibrated LinearSVC pipeline and offline experiments.
- **pandas** for dataset loading and evaluation summaries.
- **SQLite** for local learner attempts, review records, and generated-question workflow data.
- **pytest** for application, model-policy, persistence, and validation tests.
- **Optional integrations:** boto3 for AWS adapters; Gemini and Bedrock provider support are opt-in and not live-verified here.

## Models and evaluation

The active application loads the checked-in calibrated LinearSVC pipeline from results/calibrated_model.joblib; preprocessing and the classifier are packaged together. The fixed threshold is stored in results/threshold.json. It does not consume question or concept features at inference time.

The saved test evaluation contains 139 held-out answers from project-authored/curated data. The confidence policy automatically decided 62.6% and sent 37.4% to review. On that test artifact, false positives on correct answers were 3.3%, false negatives on misconception answers were 0.0%, and the automatic error rate was 2.3%. The answer-only baseline had 100% coverage, 25.0% false positives, 3.8% false negatives, and 15.8% automatic error rate. These are offline results, not estimates of classroom accuracy. The reduced automatic error comes with lower automatic coverage.

Separate group-aware experiments compared LinearSVC, Logistic Regression, Random Forest, CNN, and BiLSTM across answer-only and contextual inputs. A base_id-grouped split used 417 training, 140 validation, and 139 test rows. Candidate selection used validation macro-F1 only; the final test set was not used for selection. The validation-selected research candidate was Logistic Regression with answer-only input (validation macro-F1 0.853, test macro-F1 0.719). LinearSVC answer-only test macro-F1 was 0.748. Random Forest with question+answer had a higher observed test macro-F1 of 0.855, but was not selected because its validation score was lower. That test-only difference is not evidence to replace the active model. Context effects varied by model, and the project-data concept/label associations may create shortcuts.

Detailed results, per-class reports, split definitions, and dataset audits are summarized in the [final technical report](deliverables/Adaptive_Tutor_AI_Final_Report.md). In the offline evaluation, each misconception class has only 8–9 held-out examples, so class-level estimates are noisy.

## Dataset

The active file data/misconceptions.csv has 696 records, 270 base_id groups, 8 concepts, 18 distinct questions, and 10 labels. It contains handwritten, generated_reviewed, and augmented source values, but repository evidence does not verify classroom origin or independent human review for every record. Describe it as controlled project data, not verified real student data.

The separate research_v0_3/ corpus has 6,600 procedural synthetic responses, 160 questions, 4 concepts, and 12 misconception labels. Its rows are marked pending_human_review. It remains outside the active model and its metrics. Both corpus limitations and taxonomy details are described in the [final technical report](deliverables/Adaptive_Tutor_AI_Final_Report.md) and the research [dataset card](research_v0_3/docs/DATASET_CARD.md).

## Question generation and review

The teacher interface can optionally request written or multiple-choice question drafts through a Bedrock provider. Deterministic checks cover payload schema, required fields, question type, concept, duplicates, answer key, rubric/key points, difficulty, placeholders, and source answer alignment. An optional semantic review is an additional signal, not an authority. Valid candidates remain pending until a teacher verifies and approves them. Unreviewed or invalid drafts are excluded from the student bank. Provider availability and live Bedrock behavior have not been validated here. The app does not claim a separate generated-explanation workflow.

## Run locally

Use Python 3.11, which matches the project's pinned scikit-learn and deployment container versions. In PowerShell from the repository root:

~~~powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
~~~

Open the local URL printed by Streamlit (normally http://localhost:8501). Use the sidebar to switch between Student, Teacher, and Dataset lab. Stop the server with Ctrl+C.

Run the tests with:

~~~powershell
.\.venv\Scripts\python.exe -m pytest -q
~~~

The optional deep-learning research scripts require requirements-dl.txt. They are not needed to run the demo. Do not run training scripts as part of ordinary application startup; training can write research artifacts, and decision_layer.py can replace production artifacts if deliberately invoked.

## Optional integrations

- **Gemini:** install requirements-gemini.txt, provide the key through local Streamlit secrets or documented environment configuration, and use only the explicit synthetic/anonymized research opt-in. Gemini feedback is uncalibrated and is not saved to learner history. A LinearSVC fallback is present. Do not commit keys.
- **Bedrock:** disabled unless an operator explicitly enables the adapter. Hints have basic format checks and static fallback; the current checks do not prove semantic safety.
- **AWS/SageMaker:** see [AWS_INTEGRATION.md](AWS_INTEGRATION.md) and [AWS_SAGEMAKER_DEPLOYMENT.md](AWS_SAGEMAKER_DEPLOYMENT.md). Files include API, Lambda, DynamoDB, and optional SageMaker scaffolding. No live deployment is evidenced. AWS Academy permissions, networking, dependencies, IAM, and endpoint cost are environment-dependent.

## Future improvements

- Collect consented student responses and have subject experts independently review labels before external evaluation.
- Expand question-bank coverage and have educators review difficulty and misconception boundaries.
- Evaluate on new response groups and unseen questions before changing the active model or threshold.
- Add authentication, role-based teacher access, privacy review, and operational monitoring before any classroom deployment.
- Validate optional provider integrations and AWS/SageMaker deployment in an authorized environment before describing them as operational.

## Limitations and deployment status

- No login or identity binding; the student ID is a local demo profile key, and the teacher page is unauthenticated.
- The model can accept an unclear answer or miss a misconception; its input guard is limited and the training/evaluation data is small and project-curated.
- The learner evidence score and activity rules are an explainable demo mechanism, not a validated knowledge-tracing model or evidence of learning gains.
- Question bank coverage is limited, and existing difficulty values are not teacher-reviewed.
- No real classroom efficacy, real-student validation, production privacy/security review, load testing, or live external-provider validation is documented.
- AWS/SageMaker files are not a deployed service and do not connect to the local Streamlit app.

## Project structure

| Path | Purpose |
|---|---|
| streamlit_app.py, app_pages/ | Three-page local Streamlit application |
| adaptive_engine.py, decision_layer.py | Model-backed three-outcome prediction policy |
| learner_store.py, adaptive_policy.py | Local attempt/mastery evidence and next-activity rules |
| review_store.py, app_pages/teacher.py | Teacher review persistence and interface |
| question_bank.py, question_generation.py, question_validation.py | Question bank, optional generation, validation, and approval |
| data/ | Active project dataset and templates |
| results/ | Production model, threshold, and offline evaluation artifacts |
| research_v0_3/ | Separate synthetic research data, audits, and scripts |
| aws/, aws_lambda/, sagemaker/ | Not-live deployment preparation |
| tests/ | Automated regression, integration, and artifact checks |

## Final project deliverables

- [Presentation content and speaker notes](docs/PRESENTATION_CONTENT.md)
- [Editable 15-slide presentation](deliverables/Adaptive_Tutor_AI_Final_Presentation.pptx) and [Markdown slide source](deliverables/Adaptive_Tutor_AI_Final_Presentation.md)
- [Academic report (Markdown)](deliverables/Adaptive_Tutor_AI_Final_Report.md), [DOCX](deliverables/Adaptive_Tutor_AI_Final_Report.docx), and [PDF](deliverables/Adaptive_Tutor_AI_Final_Report.pdf)
- [Architecture diagram (SVG)](docs/architecture.svg)

## Acknowledgments and licensing

No contributor roster or project license is established in this repository. Check the redistribution terms for the merged source, data, model artifacts, and research snapshot before publishing or assigning a license.
