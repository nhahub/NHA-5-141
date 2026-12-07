# Adaptive Tutor AI: Final Presentation

16 slides, planned at about 15 minutes. Slide content is followed by the speaker script, which is also in the PowerPoint notes. All metrics are offline results on project data, not real-student accuracy.

## Slide 1. Adaptive Tutor AI

- Diagnosing machine-learning misconceptions, abstaining when unsure, and choosing the next practice question
- Basmala, graduation project, December 2026

**Speaker script (0.5 min):** Good morning. This is Adaptive Tutor AI, a graduation-project prototype. It reads a short written answer about a machine-learning concept and either accepts it, gives a hint for a likely misconception, or hands it to a teacher. Everything numerical in this talk comes from offline tests on the project's own data, not from a classroom.

## Slide 2. Why diagnose misconceptions

- A wrong answer has a cause: "Pooling makes the feature map larger" is a specific misunderstanding that a hint can target.
- Wrong feedback can mislead: A model that always answers also states its mistakes with the same authority.
- So the tutor may abstain: Low-confidence answers go to a teacher. They are never silently counted as correct.

**Speaker script (0.75 min):** Marking an answer wrong tells a student little. If we can name the misunderstanding, we can respond to it. But automatic diagnosis can be wrong, and a student may believe it. So the central design choice is that the system is allowed to say it is not confident, and a person takes over.

## Slide 3. Student workflow

- 1 Choose: Pick one of 18 bank prompts or write a question
- 2 Answer: Explain in your own words
- 3 Outcome: Accepted, hint, or held for review
- 4 Next step: A rule-based follow-up question and saved history
- The page opens on "Gemini first". That optional research preview saves nothing. The saved workflow is "LinearSVC directly".

**Speaker script (0.75 min):** The student chooses a question, writes an answer, gets one of three outcomes and a suggested next question. One detail matters: the page currently opens with Gemini selected. That path is a research preview on synthetic questions and does not save attempts or reviews. The tutor workflow this project evaluates is the LinearSVC option, so that is what I will demonstrate.

## Slide 4. Teacher workflow

- Sees pending answers with the model's guess and confidence
- Chooses a final label; nothing is pre-selected
- Adds optional feedback for the student
- The label updates learner evidence, not the model
- Demo only: the page has no login

**Speaker script (0.75 min):** Withheld answers appear in the teacher queue. The teacher sees the answer and the model's guess, picks a final label, and can leave feedback. The label counts toward the student's evidence but does not retrain anything. There is no authentication yet, which is one reason this is not ready for a real class.

## Slide 5. Architecture

- Local application: Streamlit, decision engine, calibrated LinearSVC, SQLite, adaptive policy
- Optional or not verified: Gemini, Bedrock, AWS deployment files
- Research only: context-aware models and synthetic corpus
- Diagram drawn from the source code; docs/architecture.svg is not in the repository

**Speaker script (1 min):** The top part is what runs today. The answer passes a vocabulary and uncertainty guard and the calibrated classifier, and the result is stored locally. Along the bottom, with dashed borders, are the parts outside the verified path: Gemini, the AWS files, which have never been deployed, and the research work.

## Slide 6. One model, three outcomes

- Calibrated LinearSVC · word and character TF-IDF · answer text only · 10 classes
- accept_correct: Confidence ≥ 0.65 and the top class is "correct". Positive mastery evidence.
- misconception_hint: Confidence ≥ 0.65 and the top class is a misconception. Static hint; negative evidence.
- needs_review: Confidence < 0.65, or the input guard fires. No diagnosis; no evidence until a teacher decides.

**Speaker script (1 min):** The live model is a linear support vector classifier over TF-IDF features, with sigmoid calibration so scores behave roughly like probabilities. It reads only the answer, not the question. The saved threshold is 0.65. Above it, the answer is accepted or gets a hint. Below it, or when the answer says "not sure" or uses unfamiliar vocabulary, it goes to review.

## Slide 7. Two datasets, kept separate

- Active project data: 696 rows in 270 answer groups; 8 concepts, 18 questions, 10 labels; 426 augmented, 162 handwritten, 108 "generated_reviewed"; Split by group: 417 train, 140 validation, 139 test; Used by the live model
- Synthetic research corpus: 6,600 procedurally synthetic responses; 4 concepts, 160 questions, 12 misconception labels; All pending human review; Not used to train or evaluate the live model; Shown in Dataset lab; supplies Gemini preview questions

**Speaker script (1 min):** There are two datasets and they should not be confused. The active one is small, authored and curated by the project, and much of it is augmentation. Its labels do not prove any row came from a real student. The large 6,600-row corpus is procedurally generated and still waiting for human review, so none of my results use it.

## Slide 8. Threshold chosen on validation data

- Rule: most coverage with false positives ≤ 5% and false negatives ≤ 5%
- Result: 0.65
- At 0.65: coverage 71.4%, FP 5.0%, FN 2.5%
- The test split played no part in the choice

**Speaker script (0.75 min):** I swept thresholds on the validation split only. The rule was to automate as many answers as possible while keeping both kinds of harmful error at or below five percent. 0.65 is the first threshold that satisfies it. Raising the threshold further reduces errors but sends many more answers to the teacher.

## Slide 9. Fewer errors, at the price of coverage

- False positives on correct answers: 25.0% → 3.3%
- Automatic error rate: 15.8% → 2.3% (2 of 87)
- Cost: 37.4% of answers go to a teacher
- Offline project-data test, n = 139; not classroom accuracy

**Speaker script (1.25 min):** On 139 held-out answers, a model that always answers wrongly flags one correct answer in four. With the decision layer that falls to 3.3 percent, and among automatic decisions only 2 of 87 are wrong. No misconception was accepted as correct in this test, although with this sample size the 95 percent upper bound is still about 4.6 percent. The price is that more than a third of answers need a person.

## Slide 10. Coverage is uneven across classes

- learning rate (gradient descent): all 9 answers went to review
- Only 8 or 9 test answers per misconception
- Correct answers: 43 of 60 decided automatically

**Speaker script (0.75 min):** The average hides large differences. Every gradient-descent learning-rate answer was sent to review, so the system currently gives no automatic help for that misconception. Other classes are mostly automated. With eight or nine test examples per class, I would treat these as signals about where to collect data rather than precise rates.

## Slide 11. Research: does context help?

- Logistic Regression, answer (selected): validation 0.853, test 0.719
- LinearSVC, concept + answer: validation 0.850, test 0.843
- LinearSVC, answer: validation 0.821, test 0.748
- Random Forest, question + answer: validation 0.810, test 0.855
- CNN, answer: validation 0.803, test 0.750
- BiLSTM, question + answer: validation 0.789, test 0.686
- 20 candidates; selection by validation Macro-F1, never by test
- Selected minus LinearSVC (answer) on test: -0.029, 95% interval -0.093 to +0.025: inconclusive
- Concept input can shortcut the label in 7 of 8 concepts
- Different split from the live-model results, so do not compare across slides
- No candidate was promoted

**Speaker script (1 min):** I also tested whether adding the question or concept helps, across five model families. Selection used validation only. The forest has the best test score, but picking it for that reason would be using the test set to choose. The selected candidate is not clearly better than LinearSVC. Note also that this benchmark grouped the data slightly differently, so its LinearSVC score of 0.748 is not comparable with the 0.849 from the earlier benchmark. The live model stayed unchanged.

## Slide 12. Adaptive learning loop

- Review pending: Wait for the teacher; no evidence counted
- Misconception: Targeted practice on the same concept
- Same misconception twice in a row: Contrastive item, or ordinary practice if none exists
- Correct, score ≥ 0.8 (2+ items): Harder, only with teacher-rated difficulty
- Correct, score < 0.5 (2+ items): Easier, only with teacher-rated difficulty
- Other correct answers: More practice on the concept
- Score = correct evidence / all evidence. Rules, not a validated knowledge-tracing model.

**Speaker script (1 min):** The adaptive layer is deliberately simple rules that anyone can read. It counts confident outcomes and teacher labels per concept. Repeating a misconception triggers a contrast exercise if the bank has one. Because the current bank has no teacher-rated difficulty, the system does not pretend to offer easier or harder questions. I make no claim that this improves learning.

## Slide 13. Generated questions need a teacher

- Draft: Bedrock, off by default
- Checks: Schema, source answer, key points, rubric, duplicates, MCQ key
- Pending: Semantic check is advice only
- Teacher: Named reviewer confirms the content
- Bank: Revalidated, then added
- Nothing is auto-approved
- Checks test structure, not teaching quality
- Tested with a fake provider; no live Bedrock call

**Speaker script (0.75 min):** The teacher page can optionally request draft questions. A draft has to pass fixed checks, for example its answer must match an existing reference answer, and then it waits. Only a teacher can approve it, and it is checked again at that moment. This workflow is tested with a stand-in provider. I have not run it against the real service.

## Slide 14. Demonstration flow

- Select "LinearSVC directly"
- Conv vs pooling question: "It increases the spatial resolution of the feature map." → hint
- MaxPooling question: "I am not sure, maybe it does something to the image." → review
- Teacher page: label it and add feedback
- Student page: see the update

**Speaker script (2 min):** Switch to the LinearSVC option first. Type the first answer on the convolution versus pooling question and show the pooling hint and the suggested follow-up. Then submit the uncertain answer on the MaxPooling question and show that no diagnosis appears. Open the teacher page, label it, and return to the student page. If the live demo fails, use the screenshots on this slide.

## Slide 15. What was verified

- Main test suite: 167 passed
- Context benchmark tests: 26 passed
- Artifact verifier: 23 artifacts verified
- Saved test metrics: Reproduced
- SageMaker server, local, no Docker: /ping and /invocations 200
- Not run: Docker image build, AWS SAM validation, AWS deployment, Live Gemini or Bedrock calls, Re-running research experiments, Any study with students

**Speaker script (0.75 min):** On the current main branch, with Python 3.11 and scikit-learn 1.8.0, all 167 tests passed and the saved test numbers reproduce from the saved model. The server script check was run separately on Python 3.13. On the right is what I could not or did not verify. In particular, nothing has been deployed to the cloud.

## Slide 16. Limitations and next steps

- Limitations: Small, curated data with unverified provenance; Answer-only model; shallow input guard; No evidence of classroom accuracy or learning gains; No login; not production ready
- Next: Collect consented, teacher-labelled responses; Add more misconceptions and questions per concept; Teacher review of hints and difficulty; Authentication, privacy review, then deployment
- Takeaway: abstaining cuts automatic errors on project data; real students are the open question

**Speaker script (1 min):** To summarize: letting the model abstain cuts its automatic errors sharply on our own data, and keeps a teacher in the loop. What we do not know is whether this holds for real students. The next step is therefore data, collected with consent and labelled by teachers, before any claim about classroom use. Thank you, and I am happy to take questions.
