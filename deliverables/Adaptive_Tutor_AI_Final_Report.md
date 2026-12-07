# Adaptive Tutor AI

**Final Technical Report**

Diagnosing machine-learning misconceptions with a confidence-gated classifier, teacher review and rule-based adaptive practice

Prepared by: Basmala

Repository: github.com/basmalaazab/depi (branch `main`, commit `4507705`)

December 2026

## Abstract

Adaptive Tutor AI is a prototype that reads a student's short written answer about a machine-learning concept and decides whether to accept it, give a hint for a likely misconception, or send it to a teacher. The live model is a sigmoid-calibrated linear support vector classifier (LinearSVC) over word and character TF-IDF features. It receives the answer text only and predicts one of ten classes. A confidence threshold of 0.65, chosen on validation data, controls when the system withholds a diagnosis.

On 139 held-out answers from the project's own dataset, the confidence policy decided 62.6% automatically and sent 37.4% to review. Compared with an uncalibrated classifier that always answers, false positives on correct answers fell from 25.0% to 3.3% and the error rate among automatic decisions fell from 15.8% to 2.3%. One misconception class received no automatic decision at all. These are offline results on project-authored and curated text. They do not measure accuracy with real students, classroom effectiveness or learning gains. AWS deployment files exist but nothing has been deployed.

## 1 Introduction

### 1.1 Motivation

A wrong answer can reflect a specific misunderstanding, such as believing that pooling enlarges a feature map or that a larger model always generalizes better. Naming that misunderstanding lets a tutor respond to it. A classifier that is wrong can also mislead a student, so the project treats "I am not confident enough" as a first-class outcome and routes those answers to a person. This follows the classical reject option, which trades coverage for a lower error rate [1].

### 1.2 Objectives

- Classify a short answer as correct or as one of nine listed misconceptions.
- Withhold the diagnosis when the model is not confident.
- Let a teacher label withheld answers and leave feedback.
- Choose a follow-up question from recorded evidence using rules that can be read and explained.
- Keep any generated question out of the student bank until a teacher approves it.

### 1.3 Scope

This report describes the code and checked-in artifacts at commit `4507705`. Where older project documents differ from the current code or test results, the code and the checks run for this report take precedence.

## 2 System overview

### 2.1 Architecture

![Figure 1. System architecture. The file docs/architecture.svg was not present in the repository, so this diagram was drawn from the source code for this report.](figures/architecture_generated.png)

**Table 1.** Active, optional and research-only components.

| Component | Status | Notes |
|---|---|---|
| Calibrated LinearSVC and threshold policy | Active | `results/calibrated_model.joblib`, `results/threshold.json` |
| Student and Teacher pages, SQLite storage | Active, local | Streamlit application |
| Rule-based adaptive policy | Active | `adaptive_policy.py` |
| Gemini answer check | Optional research preview | Selected by default on the Student page; needs an API key |
| Bedrock hints and question drafts | Optional, off by default | No live call verified |
| API Gateway, Lambda, DynamoDB, SageMaker | Prepared only | Not deployed or live-tested |
| Context-aware models | Research only | Not promoted to live inference |
| `research_v0_3` corpus and candidates | Research only | Synthetic, pending human review |

### 2.2 Student workflow

The Student page offers two ways to check an answer. **"Gemini first (automatic LinearSVC fallback)" is selected by default.** That path uses synthetic research questions, requires the user to confirm that the text is synthetic or anonymized, and saves no attempt, grade or review. If Gemini is not configured or fails, LinearSVC checks the same answer.

The regular workflow is **"LinearSVC directly"**:

- The student picks one of the bank's prompts or writes a custom question, then submits an answer.
- The engine returns one of three outcomes and the attempt is saved under a demo student ID.
- For a withheld answer, no diagnosis or confidence value is shown to the student.
- The page recommends a next question and shows the attempt history and per-concept evidence.

![Figure 2. Student page after a confident misconception prediction (real screenshot of the local application).](figures/screen_student_hint.png)

![Figure 3. Student page when an answer is withheld for review (real screenshot).](figures/screen_student_review.png)

### 2.3 Teacher workflow

The Teacher page shows the saved test metrics and the queue of pending answers. The teacher chooses a final label (a model class, or `incorrect` for a wrong answer with no listed misconception) and may add a name and feedback. The model's guess is shown but is not pre-selected. The saved label updates the student's evidence. It does not retrain the model.

![Figure 4. Teacher review queue (real screenshot).](figures/screen_teacher_queue.png)

## 3 Data

### 3.1 Active project dataset

`data/misconceptions.csv` holds 696 rows in 270 `base_id` groups, covering 8 concepts, 18 questions and 10 labels. A `base_id` ties an original answer to its augmented variants, so splits are made by group and never by row.

**Table 2.** Provenance values in the active dataset.

| `source` value | Rows |
|---|---:|
| augmented | 426 |
| handwritten | 162 |
| generated_reviewed | 108 |
| Total | 696 |

These values do not show that any row is a real classroom submission, and the repository holds no independent record of human review. This report calls the data **project-authored and curated**.

**Table 3.** Labels and rows in the active dataset.

| Label | Concept | Rows |
|---|---|---:|
| correct | all concepts | 299 |
| loss_vs_accuracy | Training Metrics | 46 |
| k_effect_knn | KNN | 45 |
| regression_vs_classification | Logistic Regression | 45 |
| margin_vs_memorization | SVM | 45 |
| complexity_vs_generalization | Overfitting | 44 |
| pooling_function_confusion | CNN | 44 |
| conv_vs_pool | CNN | 44 |
| backprop_vs_forward | Neural Networks | 43 |
| learning_rate_gd | Gradient Descent | 41 |

Seven of the eight concepts have a single misconception label, so the concept nearly determines the label. Any model that receives the concept can exploit this shortcut.

### 3.2 Separate synthetic research corpus

`research_v0_3/` contains 6,600 procedurally generated responses over 4 concepts, 160 questions and 12 misconception labels. All are marked pending human review. It is **not** used to train, calibrate or evaluate the active model, or in the benchmarks of Section 5. The Dataset lab page displays it, and the Gemini preview draws its questions and sample answers from its training split.

## 4 Methodology of the active model

### 4.1 Features and classifier

The pipeline joins two TF-IDF representations [2]: word unigrams and bigrams, and character 3- to 5-grams within word boundaries. The classifier is a LinearSVC (C = 1.0, balanced class weights), a linear support vector method [3] implemented through LIBLINEAR [4] in scikit-learn [5]. The project pins scikit-learn 1.8.0.

### 4.2 Split and calibration

`StratifiedGroupKFold` with 5 folds and seed 42 gives 417 training, 140 validation and 139 test rows with no `base_id` shared between them. SVM scores are turned into probabilities with sigmoid (Platt) calibration [6], fitted on the training rows only with 3 group-aware inner folds. Expected calibration error was 0.108 on validation and 0.166 on test (10 equal-width bins; the test value was computed for this report). Calibration is therefore approximate, and confidence values should not be read as exact probabilities of being right [7].

### 4.3 Three-outcome decision policy

**Table 4.** Decision outcomes.

| Outcome | Condition | Student sees | Mastery evidence |
|---|---|---|---|
| `accept_correct` | Confidence at least 0.65 and top class `correct` | Predicted correct | Positive |
| `misconception_hint` | Confidence at least 0.65 and top class a misconception | Misconception and static hint | Negative |
| `needs_review` | Confidence below 0.65, or input guard triggered | No diagnosis | None until a teacher decides |

The **input guard** also forces review when the answer states uncertainty (for example "not sure" or "I don't know"), when fewer than 60% of its tokens are in the model vocabulary, or when it has fewer than two known content words. It is a vocabulary check, not a test of whether the answer addresses the question.

The hints are fixed text. A comment in `adaptive_engine.py` describes them as placeholders that a teacher should review.

### 4.4 Threshold selection

Thresholds from 0.40 to 0.95 were swept on validation data. The rule was to maximize coverage subject to false positives of at most 5% of correct answers and false negatives of at most 5% of misconception answers. This selected 0.65 (coverage 71.4%, false positives 5.0%, false negatives 2.5%). No class-specific threshold was adopted.

![Figure 5. Validation threshold sweep.](figures/threshold_sweep.png)

## 5 Offline evaluation

All results in this section come from the project dataset. **They are not real-student or classroom accuracy.** The test split was inspected during development, so it is a prototype estimate and not a fresh independent evaluation.

### 5.1 Active model on the test split

**Table 5.** Test results, n = 139. The baseline is an uncalibrated LinearSVC that always answers.

| Measure | Baseline | Decision layer (0.65) |
|---|---:|---:|
| Automatic coverage | 100.0% | 62.6% |
| Sent to review | 0.0% | 37.4% |
| False positives on correct answers | 25.0% | 3.3% |
| False negatives on misconception answers | 3.8% | 0.0% |
| Error rate among automatic decisions | 15.8% | 2.3% |
| Macro-F1, automatic decisions | 0.849 | 0.892 |
| Macro-F1, review counted as a miss | 0.849 | 0.684 |

![Figure 6. Baseline and decision layer on the same test rows.](figures/test_comparison.png)

The decision layer made 87 automatic decisions, 2 of them wrong. The 95% Wilson intervals [8], computed for this report, are 0.6% to 8.0% for the automatic error rate (2 of 87), 0.9% to 11.4% for false positives (2 of 60) and 0.0% to 4.6% for false negatives (0 of 79). Because related augmented rows are not independent, the true uncertainty is likely wider.

These figures apply the threshold only. Running the full engine, including the input guard, over the same rows changes 1 of 139 decisions (coverage 61.9%).

### 5.2 Results by class

**Table 6.** Test results by true class.

| Class | Test answers | Automatic | Sent to review |
|---|---:|---:|---:|
| backprop_vs_forward | 8 | 5 | 3 |
| complexity_vs_generalization | 9 | 5 | 4 |
| conv_vs_pool | 8 | 4 | 4 |
| correct | 60 | 43 | 17 |
| k_effect_knn | 9 | 4 | 5 |
| learning_rate_gd | 9 | 0 | 9 |
| loss_vs_accuracy | 9 | 8 | 1 |
| margin_vs_memorization | 9 | 8 | 1 |
| pooling_function_confusion | 9 | 5 | 4 |
| regression_vs_classification | 9 | 5 | 4 |

![Figure 7. Automatic decisions and review by class.](figures/per_class_coverage.png)

All nine `learning_rate_gd` answers went to review. With 8 or 9 examples per misconception class, per-class figures are very noisy.

![Figure 8. Confusion matrix of the decision layer on test data. The last column is review, not a diagnosis.](../results/confusion_matrix_decision_layer.png)

### 5.3 Earlier model comparison

**Table 7.** Saved answer-only comparison (`results/ml_benchmark.csv`), same split as the active model.

| Model | Validation Macro-F1 | Test Macro-F1 | Unseen-question Macro-F1 |
|---|---:|---:|---:|
| LinearSVC | 0.834 | 0.849 | 0.733 |
| Logistic Regression | 0.822 | 0.837 | 0.727 |
| Random Forest | 0.695 | 0.750 | 0.618 |
| Decision Tree | 0.494 | 0.643 | 0.511 |

LinearSVC ranked first on validation Macro-F1. The lower unseen-question scores show that performance drops on a question the model did not train on.

### 5.4 Context-aware research benchmark

The benchmark in `results/priority1/` compares five model families on four inputs. Candidate selection used **validation Macro-F1 only**.

**Table 8.** All 20 research candidates.

| Model | Input | Validation Macro-F1 | Test Macro-F1 |
|---|---|---:|---:|
| LinearSVC | answer | 0.821 | 0.748 |
| LinearSVC | question + answer | 0.816 | 0.784 |
| LinearSVC | concept + answer | 0.850 | 0.843 |
| LinearSVC | question + concept + answer | 0.793 | 0.784 |
| Logistic Regression | answer (selected) | 0.853 | 0.719 |
| Logistic Regression | question + answer | 0.773 | 0.770 |
| Logistic Regression | concept + answer | 0.828 | 0.845 |
| Logistic Regression | question + concept + answer | 0.750 | 0.770 |
| Random Forest | answer | 0.749 | 0.658 |
| Random Forest | question + answer | 0.810 | 0.855 |
| Random Forest | concept + answer | 0.746 | 0.814 |
| Random Forest | question + concept + answer | 0.781 | 0.849 |
| CNN | answer | 0.803 | 0.750 |
| CNN | question + answer | 0.764 | 0.727 |
| CNN | concept + answer | 0.738 | 0.789 |
| CNN | question + concept + answer | 0.783 | 0.730 |
| BiLSTM | answer | 0.454 | 0.526 |
| BiLSTM | question + answer | 0.789 | 0.686 |
| BiLSTM | concept + answer | 0.592 | 0.648 |
| BiLSTM | question + concept + answer | 0.674 | 0.659 |

Random Forest with question and answer has the highest test score, but choosing it for that reason would misuse the holdout. The validation-selected Logistic Regression differs from answer-only LinearSVC on test Macro-F1 by -0.029 (95% group-bootstrap interval -0.093 to +0.025), which is inconclusive. No candidate replaced the live model.

**This benchmark uses a different split from Sections 5.1 to 5.3.** `priority1_experiments.py` converts `base_id` to text before grouping, which changes the fold assignment. This was confirmed for this report by reproducing the saved research folds. It explains why LinearSVC answer-only shows 0.748 here and 0.849 in Table 7. The two sets of numbers must not be compared directly.

## 6 Adaptive learning loop

Evidence for a concept is the set of confident automatic outcomes plus teacher-labelled reviews. The score is the number of correct evidence items divided by the total. A pending review contributes nothing.

**Table 9.** Next-activity rules in `adaptive_policy.py`.

| Situation | Action |
|---|---|
| Review still pending | Wait for the teacher |
| Misconception (predicted or teacher-labelled) | Targeted practice on the same concept |
| Same misconception twice or more in a row | Contrastive question, or ordinary practice if none exists |
| Correct, at least 2 evidence items, score below 0.5 | Easier question, only with reviewed difficulty |
| Correct, at least 2 evidence items, score 0.8 or higher | Harder question, only with reviewed difficulty |
| Other correct outcomes | More practice on the concept |
| Custom question | No recommendation, since it has no concept |

The current bank has 18 prompts and no teacher-reviewed difficulty ratings, so it does not claim to serve easier or harder questions. This is a transparent rule set, not a validated knowledge-tracing model such as that of Corbett and Anderson [9].

## 7 Question generation and teacher approval

Draft generation with Amazon Bedrock is disabled unless an operator enables it and sets a model ID. A draft must pass deterministic checks before it is queued:

- exactly the expected fields, a known concept and a difficulty from 1 to 5;
- a `source_reference` equal to an existing reference answer, with `correct_answer` equal to it;
- key points found in that reference, and for written questions at least two key points covered by the rubric;
- for multiple choice, 2 to 6 distinct options and an answer key that matches its option;
- a prompt ending in a question mark that is not a duplicate or near-duplicate, with no placeholders.

An additional model-based semantic review is recorded but never approves anything. A valid draft stays pending until a named teacher confirms the content checks. The draft is validated again at approval and only then written to the reviewed question file. These checks test structure and consistency, not teaching quality. The workflow is tested with a fake provider.

## 8 AWS preparation

The repository contains an IAM-protected API template with three routes, a Lambda container, DynamoDB tables and a custom SageMaker inference container. The Streamlit application uses local SQLite and does not call this API. No stack or endpoint has been created. The API's student ID is supplied by the caller and is not bound to an authenticated identity.

## 9 Verification

The checks below were run for this report on commit `4507705` with Python 3.11.18, scikit-learn 1.8.0 and NumPy 2.4.6 unless stated.

**Table 10.** Checks run for this report.

| Check | Result |
|---|---|
| Main test suite (`python -m pytest -q`) | 167 passed |
| Context benchmark tests | 26 passed |
| `verify_priority1_artifacts.py` | Passed, 23 artifacts verified |
| Test metrics recomputed from the saved model | Match Table 5 |
| Calibrated model refitted in memory on the training split | Probabilities within 0.00002 of the saved model on test rows |
| Local application: hint and review paths, teacher queue | Ran; screenshots captured |
| SageMaker server script run locally, outside Docker (Python 3.13) | `/ping` and `/invocations` returned 200 |

**Table 11.** Checks not run or blocked.

| Check | Reason |
|---|---|
| Docker image build | No Docker daemon available |
| `sam validate` | AWS SAM CLI not installed |
| AWS deployment or live endpoint | Out of scope; no credentials used |
| Live Gemini or Bedrock calls | Out of scope |
| Re-running the deep-learning and context experiments | Not run; saved artifacts are reported |
| GitHub Actions status for this commit | Not checked |
| Evaluation with real students | No such data exists |

Older documents report 151, 152 and 156 passing tests. Those were earlier states of the repository.

## 10 Ethical and privacy considerations

- Model feedback is a prediction and should not be used as a grade.
- The demo student ID is not a login. Neither the Student nor the Teacher page authenticates anyone.
- Answers are stored in a local SQLite file. A real deployment needs consent, access control, retention rules and a privacy review.
- The Gemini path sends the question and answer to Google. The confirmation box relies on the user's honesty.
- The training text has not been shown to represent real students, including second-language writers.
- Human review is only a safeguard if a teacher has time to do it; 37.4% of test answers went to review.
- The repository has no licence file.

## 11 Limitations and future work

### 11.1 Limitations

- Small, project-authored dataset with heavy augmentation and unverified provenance.
- English only, with eight concepts and nine misconceptions.
- The live model ignores the question, so it cannot tell whether an answer fits it.
- Confident answers can still be wrong, and the input guard is shallow.
- For answers held back by the input guard, the page also says the model is below its confidence threshold, which is not always true.
- The mastery score has not been validated and learning gains have not been measured.
- No authentication, load testing or production operation.

### 11.2 Future work

- Collect consented, anonymized, teacher-labelled responses to several questions per concept.
- Add more than one misconception per concept to remove the concept shortcut.
- Re-evaluate on unseen questions and students, with repeated splits.
- Have teachers review hints and question difficulty.
- Add identity and access control before any classroom use, then complete deployment checks.

## 12 Conclusion

The project delivers a working local loop: classify, abstain when unsure, let a teacher decide, and choose the next question by explicit rules. On its own held-out data, abstention sharply lowers automatic errors at the cost of sending more than a third of answers to a person. The main open question is whether this behaviour holds for real students, and answering it requires data the project does not yet have.

## References

[1] C. K. Chow, "On optimum recognition error and reject tradeoff," *IEEE Transactions on Information Theory*, vol. 16, no. 1, pp. 41-46, 1970.

[2] G. Salton and C. Buckley, "Term-weighting approaches in automatic text retrieval," *Information Processing & Management*, vol. 24, no. 5, pp. 513-523, 1988.

[3] C. Cortes and V. Vapnik, "Support-vector networks," *Machine Learning*, vol. 20, pp. 273-297, 1995.

[4] R.-E. Fan, K.-W. Chang, C.-J. Hsieh, X.-R. Wang and C.-J. Lin, "LIBLINEAR: A library for large linear classification," *Journal of Machine Learning Research*, vol. 9, pp. 1871-1874, 2008.

[5] F. Pedregosa et al., "Scikit-learn: Machine learning in Python," *Journal of Machine Learning Research*, vol. 12, pp. 2825-2830, 2011.

[6] J. Platt, "Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods," in *Advances in Large Margin Classifiers*, MIT Press, 1999, pp. 61-74.

[7] C. Guo, G. Pleiss, Y. Sun and K. Q. Weinberger, "On calibration of modern neural networks," in *Proc. 34th International Conference on Machine Learning*, PMLR 70, 2017, pp. 1321-1330.

[8] E. B. Wilson, "Probable inference, the law of succession, and statistical inference," *Journal of the American Statistical Association*, vol. 22, no. 158, pp. 209-212, 1927.

[9] A. T. Corbett and J. R. Anderson, "Knowledge tracing: Modeling the acquisition of procedural knowledge," *User Modeling and User-Adapted Interaction*, vol. 4, pp. 253-278, 1995.
