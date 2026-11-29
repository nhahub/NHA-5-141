/**
 * Curated demo question bank for the four v0.3.0 learning concepts.
 * Questions rotate without repeating within a concept until the pool is exhausted.
 * In API mode, the backend is expected to issue the question from the dataset.
 */
export const CONCEPTS = [
  {
    id: 'GD_01',
    title: 'Gradient Descent',
    description: 'Learning rate, epochs, batch updates, and gradient direction.',
    level: 'Intermediate',
    questionCount: 8,
  },
  {
    id: 'OG_01',
    title: 'Overfitting & Underfitting',
    description: 'Training error, validation error, model complexity, and generalization.',
    level: 'Intermediate',
    questionCount: 8,
  },
  {
    id: 'RC_01',
    title: 'Logistic Regression',
    description: 'Classification, probability estimates, and decision thresholds.',
    level: 'Intermediate',
    questionCount: 8,
  },
  {
    id: 'TV_01',
    title: 'Train / Validation / Test',
    description: 'Data split roles, model selection, final evaluation, and data leakage.',
    level: 'Intermediate',
    questionCount: 8,
  },
];

export const QUESTION_BANK = {
  GD_01: [
    { id: 'GD_Q001', difficulty: 'Intermediate', skill: 'Learning rate', prompt: 'Your training loss decreases for a few steps and then starts oscillating around a minimum. A teammate suggests increasing the learning rate. Is that a safe response? Explain what the learning rate controls and propose a more reliable debugging experiment.' },
    { id: 'GD_Q002', difficulty: 'Intermediate', skill: 'Epochs and updates', prompt: 'A dataset contains 1,200 training examples and the batch size is 100. Approximately how many parameter updates occur in one epoch? Explain why 12 epochs do not necessarily mean only 12 updates.' },
    { id: 'GD_Q003', difficulty: 'Intermediate', skill: 'Gradient direction', prompt: 'For a minimization problem, the gradient at the current point is positive. Using the gradient-descent update rule, explain which direction the parameter should move and why.' },
    { id: 'GD_Q004', difficulty: 'Intermediate', skill: 'Learning rate', prompt: 'Two runs use learning rates of 0.1 and 0.001. The first run moves quickly but repeatedly overshoots, while the second improves very slowly. Compare the trade-off and describe how you would choose a value using training evidence.' },
    { id: 'GD_Q005', difficulty: 'Advanced', skill: 'Convergence', prompt: 'Training loss has stopped improving, but it does not oscillate. Give two possible explanations other than “the model has converged,” and describe one experiment for each explanation.' },
    { id: 'GD_Q006', difficulty: 'Intermediate', skill: 'Epochs and updates', prompt: 'A report says that training completed 12 epochs with a learning rate of 0.005. Interpret both numbers. Which number describes the number of full passes through the training set, and which controls the update-step size?' },
    { id: 'GD_Q007', difficulty: 'Advanced', skill: 'Gradient direction', prompt: 'A developer updates a parameter using θ = θ + η∇J(θ) while trying to minimize J. Explain why the sign may be wrong for gradient descent and write the usual minimization update.' },
    { id: 'GD_Q008', difficulty: 'Intermediate', skill: 'Mini-batches', prompt: 'You increase the batch size from 32 to 128 while keeping the dataset size and number of epochs fixed. What happens to the approximate number of updates per epoch? Mention one possible trade-off.' },
  ],
  OG_01: [
    { id: 'OG_Q001', difficulty: 'Intermediate', skill: 'Overfitting', prompt: 'A model has a very low training error but a much higher validation error. What is the most likely explanation? Give one additional check that would help confirm it.' },
    { id: 'OG_Q002', difficulty: 'Intermediate', skill: 'Underfitting', prompt: 'A model performs poorly on both the training set and the validation set. Explain why this pattern may indicate underfitting and suggest two ways to investigate it.' },
    { id: 'OG_Q003', difficulty: 'Intermediate', skill: 'Generalization', prompt: 'Model A has a training error of 2% and a validation error of 19%. Model B has a training error of 15% and a validation error of 17%. Which model shows the larger generalization gap? What else would you inspect before selecting a model?' },
    { id: 'OG_Q004', difficulty: 'Advanced', skill: 'Model complexity', prompt: 'A team replaces a simple model with a much more complex model because the complex model achieves a better training score. Explain why this alone is not enough evidence that the complex model will perform better on unseen data.' },
    { id: 'OG_Q005', difficulty: 'Intermediate', skill: 'Validation behavior', prompt: 'During training, training loss keeps decreasing while validation loss starts increasing. Describe the pattern and explain one practical response. Why should the test set not be used to decide when to stop training?' },
    { id: 'OG_Q006', difficulty: 'Intermediate', skill: 'Overfitting and underfitting', prompt: 'Explain the difference between overfitting and underfitting using both training and validation errors. Include a short numerical example for each case.' },
    { id: 'OG_Q007', difficulty: 'Advanced', skill: 'Regularization', prompt: 'A model overfits even though its training accuracy is excellent. Explain how regularization or reducing model capacity could help, and identify one trade-off to monitor.' },
    { id: 'OG_Q008', difficulty: 'Intermediate', skill: 'Generalization', prompt: 'A model achieves 99% accuracy on its training data. A teammate claims this proves it will generalize well. What evidence is missing, and how would you obtain it without contaminating the final test set?' },
  ],
  RC_01: [
    { id: 'RC_Q001', difficulty: 'Intermediate', skill: 'Decision threshold', prompt: 'A classifier outputs probability estimates, and a developer chooses a threshold of 0.5 automatically. Explain why this is not always justified and describe how to select a threshold using validation data.' },
    { id: 'RC_Q002', difficulty: 'Intermediate', skill: 'Model purpose', prompt: 'A colleague says Logistic Regression must be a regression model because “regression” appears in its name. Explain its common use in classification and what its output represents.' },
    { id: 'RC_Q003', difficulty: 'Intermediate', skill: 'Target type', prompt: 'You have a target variable with three unordered categories: red, green, and blue. Would ordinary binary Logistic Regression solve this exact task directly? Explain what formulation or extension would be appropriate.' },
    { id: 'RC_Q004', difficulty: 'Advanced', skill: 'Threshold trade-off', prompt: 'In a screening system, missing a positive case is more costly than producing an extra false alarm. How might you adjust the classification threshold to increase recall, and what trade-off should you expect?' },
    { id: 'RC_Q005', difficulty: 'Intermediate', skill: 'Probability estimates', prompt: 'A Logistic Regression model assigns a score of 0.82 to an example. Explain what this score is intended to represent and why it should not automatically be described as a perfectly calibrated 82% chance.' },
    { id: 'RC_Q006', difficulty: 'Intermediate', skill: 'Precision and recall', prompt: 'As the decision threshold is raised, what commonly happens to the number of predicted positive cases? Explain the likely effects on precision and recall, noting that the exact outcome depends on the data.' },
    { id: 'RC_Q007', difficulty: 'Advanced', skill: 'Threshold selection', prompt: 'You compare thresholds 0.3, 0.5, and 0.7. Explain which dataset should guide this comparison, which metrics you would examine, and why the final test set must remain out of this decision.' },
    { id: 'RC_Q008', difficulty: 'Intermediate', skill: 'Sigmoid function', prompt: 'Explain the role of the sigmoid function in binary Logistic Regression. How does it help map a linear score to a value between zero and one, and what decision is still needed afterward?' },
  ],
  TV_01: [
    { id: 'TV_Q001', difficulty: 'Intermediate', skill: 'Split roles', prompt: 'Explain the separate roles of the training, validation, and test sets. What goes wrong if a team repeatedly chooses models using test-set scores?' },
    { id: 'TV_Q002', difficulty: 'Intermediate', skill: 'Data leakage', prompt: 'A developer scales the entire dataset before splitting it into training, validation, and test sets. Explain the leakage risk and describe the correct order of operations.' },
    { id: 'TV_Q003', difficulty: 'Advanced', skill: 'Final refit', prompt: 'After choosing hyperparameters using training and validation data, a team wants to refit the final model using both sets. Under what conditions can this be reasonable, and how must the test set be handled?' },
    { id: 'TV_Q004', difficulty: 'Intermediate', skill: 'Model selection', prompt: 'Two models are evaluated on the validation set. Model A scores 91% and Model B scores 94%. Which result can guide model selection, and what must happen before reporting a final unbiased test estimate?' },
    { id: 'TV_Q005', difficulty: 'Intermediate', skill: 'Test-set contamination', prompt: 'A team tests five model versions and keeps the one with the highest test accuracy. Explain why the final test score may now be optimistic and propose a safer workflow.' },
    { id: 'TV_Q006', difficulty: 'Advanced', skill: 'Preprocessing leakage', prompt: 'A missing-value imputer learns its replacement values from the full dataset before the split. Explain why this is leakage and how to fit and apply the imputer correctly.' },
    { id: 'TV_Q007', difficulty: 'Intermediate', skill: 'Stratified splitting', prompt: 'Your classification dataset is highly imbalanced. Explain why a stratified split may be useful and whether stratification changes the separate purposes of training, validation, and test sets.' },
    { id: 'TV_Q008', difficulty: 'Intermediate', skill: 'Split roles', prompt: 'A colleague says that training, validation, and test sets are interchangeable because all three contain labeled examples. Give a counterexample that shows why their information-flow roles are different.' },
  ],
};

const STORAGE_KEY = 'adaptive-tutor-question-rotation-v1';

function readRotationState() {
  try {
    const raw = globalThis.localStorage?.getItem(STORAGE_KEY);
    return raw ? JSON.parse(raw) : {};
  } catch {
    return {};
  }
}

function writeRotationState(state) {
  try {
    globalThis.localStorage?.setItem(STORAGE_KEY, JSON.stringify(state));
  } catch {
    // The app remains usable if browser storage is disabled.
  }
}

export function getNextDemoQuestion(conceptId, excludedIds = []) {
  const pool = QUESTION_BANK[conceptId] || [];
  if (!pool.length) throw new Error(`No demo questions are available for ${conceptId}.`);

  const state = readRotationState();
  const usedIds = Array.isArray(state[conceptId]) ? state[conceptId] : [];
  const excluded = new Set(excludedIds.filter(Boolean));
  let candidates = pool.filter((question) => !usedIds.includes(question.id) && !excluded.has(question.id));

  // Start a fresh cycle only after all questions have been used; avoid an immediate repeat.
  if (!candidates.length) {
    const lastUsed = usedIds.at(-1);
    const lastPreviewed = excludedIds.filter(Boolean).at(-1);
    candidates = pool.filter((question) => question.id !== lastUsed && question.id !== lastPreviewed);
  }
  if (!candidates.length) {
    const lastPreviewed = excludedIds.filter(Boolean).at(-1);
    candidates = pool.filter((question) => question.id !== lastPreviewed);
  }
  if (!candidates.length) candidates = pool;

  return candidates[Math.floor(Math.random() * candidates.length)];
}

export function markDemoQuestionUsed(conceptId, questionId) {
  const pool = QUESTION_BANK[conceptId] || [];
  const state = readRotationState();
  const current = Array.isArray(state[conceptId]) ? state[conceptId] : [];
  const poolIds = new Set(pool.map((question) => question.id));
  const cleanCurrent = current.filter((id) => poolIds.has(id));
  const next = cleanCurrent.includes(questionId) ? cleanCurrent : [...cleanCurrent, questionId];
  state[conceptId] = next.length >= pool.length ? [questionId] : next;
  writeRotationState(state);
}

export function getQuestionPoolSize(conceptId) {
  return (QUESTION_BANK[conceptId] || []).length;
}

export function resetQuestionRotation(conceptId) {
  const state = readRotationState();
  if (conceptId) delete state[conceptId];
  else Object.keys(state).forEach((key) => delete state[key]);
  writeRotationState(state);
}
