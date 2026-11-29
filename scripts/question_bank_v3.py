"""Newly authored v0.3.0 question bank. No question text is copied from v0.2.0 outputs."""

QUESTION_TYPES = [
    "definition", "application", "scenario_based", "concept_comparison",
    "debugging", "problem_solving", "result_interpretation", "statement_evaluation",
]

QUESTION_TEXTS = {
"GD_01": [
    # Definition (5)
    "A team is minimizing a loss for a demand model. Define the gradient, the learning rate, and an epoch, then explain how they play different roles in one training run.",
    "For a neural network whose objective is to minimize cross-entropy loss, explain what the gradient indicates and distinguish the learning-rate step size from a complete pass through the training data.",
    "A researcher is fitting a model by minimizing mean squared error. Describe the direction of a gradient-descent update and clarify what the learning-rate and epoch settings each control.",
    "Explain how gradient descent changes model parameters when a loss is being minimized. Your answer should distinguish the derivative, the update magnitude, and the number of training passes.",
    "A student says that gradient, learning rate, and epoch are three names for parts of the same setting. Define each term and explain how they interact during loss minimization.",
    # Application (5)
    "A forecasting service is minimizing mean absolute error. Describe a parameter update it can use, how you would assess the chosen step size, and what one epoch means for its training rows.",
    "A fraud model is trained to minimize a differentiable loss. Explain how its weights should be updated, what could happen if the learning rate is poorly chosen, and how epochs are counted.",
    "An engineer changes the learning rate from 0.01 to 0.001 but keeps the epoch limit at 30. Explain what changes in the optimization and what remains the same.",
    "A model is trained in mini-batches for several passes through a dataset. Explain how the gradient, learning rate, and batch sequence contribute to minimizing the stated objective.",
    "A team wants to reduce a neural network's loss while keeping the number of data passes fixed. Recommend what it should vary first and explain how it would recognize an unsuitable update size.",
    # Scenario-based (5)
    "During training of a hospital readmission model, the loss repeatedly rises and falls by large amounts. Explain what this pattern may indicate about the learning rate and how the team should investigate it while minimizing the loss.",
    "A retailer trains a demand predictor for 25 epochs and later changes its learning rate schedule. Explain why the epoch count has not been redefined and how the update steps may nevertheless change.",
    "A robotics team observes that a parameter update moves the loss uphill even though the objective is to minimize it. Explain how the gradient sign should be checked and why update size is a separate issue.",
    "A data scientist sees slow but steady loss reduction in a model trained on batches. Discuss whether increasing the learning rate is automatically safe, and explain the role of epochs in the same experiment.",
    "A clinical model uses gradient descent with a fixed number of epochs. The developer claims that doubling the learning rate doubles the number of passes over the records. Evaluate that reasoning and explain the actual relationship.",
    # Concept comparison (5)
    "Compare a small learning rate with a small epoch count. Explain why they affect training in different ways and how both should be considered when minimizing a loss.",
    "Distinguish gradient descent from gradient ascent for the same differentiable objective. State which direction is used when the goal is to minimize loss, then explain the role of step size and epochs.",
    "A colleague treats learning rate as the number of examples processed before an update. Compare that interpretation with the meaning of a mini-batch, a parameter step, and an epoch.",
    "Compare the effect of reducing the learning rate with the effect of stopping training after fewer epochs. What evidence would help you decide which change is appropriate for a minimization task?",
    "Explain the difference between the direction of a gradient and the distance travelled in an update. Include how the learning rate and the epoch counter relate to those quantities.",
    # Debugging (5)
    "A code review finds the update `theta = theta + learning_rate * gradient` in a routine whose loss must be minimized. Identify the conceptual error and explain how the learning rate and epoch loop should be interpreted.",
    "A training log records `learning_rate = 20` and `epochs = 0.02`. Diagnose the likely confusion in these settings and explain which quantity controls each optimizer step.",
    "A teammate increases the learning rate whenever validation loss oscillates, claiming that a larger step cannot overshoot a minimum. Evaluate the proposed fix and describe a safer debugging procedure.",
    "A notebook changes the learning rate but leaves the epoch count untouched, and a reviewer calls the code inconsistent. Explain whether the reviewer is correct and what should actually be checked.",
    "A developer minimizes a loss but follows the positive derivative, then reduces the epoch count when updates become unstable. Identify both reasoning problems and propose a correction.",
    # Problem solving (5)
    "You must plan a controlled experiment to choose a learning rate for a loss-minimization task. Specify what to hold constant, what to compare, and how epochs differ from update size.",
    "A model's loss falls very slowly at first and becomes unstable after a large step-size change. Propose a diagnostic sequence that separates learning-rate effects from the number of data passes.",
    "Given a differentiable loss with gradient 4 at the current parameter value, write the gradient-descent update for a positive learning rate and explain the direction of movement.",
    "Design a training log that would let another engineer tell whether poor progress is caused by an unsuitable learning rate or too few epochs. Explain the fields you would record.",
    "A team can afford only a fixed number of epochs. Describe how it can compare candidate learning rates fairly and distinguish a smaller update from fewer passes through the data.",
    # Result interpretation (5)
    "Two runs minimize the same loss for the same number of epochs. One has a steadily decreasing curve; the other oscillates and ends higher. Interpret the likely learning-rate behaviour and explain what the epoch count tells you.",
    "A training report says that the model completed 12 epochs with a learning rate of 0.005. Interpret both numbers and explain why neither value describes the gradient direction by itself.",
    "A loss curve barely changes over many epochs after the learning rate was made extremely small. Explain what can and cannot be inferred, and suggest a measured next step.",
    "A parameter update changes from 0.004 to 0.04 while the number of batches per epoch stays constant. Interpret the change in optimization behaviour without confusing it with additional epochs.",
    "For a minimization task, a one-dimensional loss increases after each update even though the step size is modest. Explain which sign or implementation details you would inspect before changing the epoch count.",
    # Statement evaluation (5)
    "Evaluate the claim: 'The largest learning rate is always best because it reaches the minimum in the fewest updates.' Give a technically sound qualification and describe how training evidence should guide the choice.",
    "Evaluate the statement: 'Gradient descent minimizes loss by moving in the direction of the positive gradient.' State the correct update direction and distinguish it from the learning-rate magnitude.",
    "A student writes, 'An epoch of 0.1 means each parameter moves by one tenth.' Explain why the statement is incorrect and define the two quantities precisely.",
    "Assess the claim that a model trained for more epochs is using a higher learning rate. Explain what an epoch counts and why more passes do not imply larger parameter steps.",
    "A developer says that if the loss curve is noisy, gradient descent must be moving in the wrong direction. Evaluate the claim and discuss how learning rate, stochastic batches, and epoch-level trends should be interpreted.",
],
"OG_01": [
    # Definition (5)
    "Define generalization in supervised learning and explain why a strong training score alone cannot establish how a model will perform on unseen examples.",
    "Explain the difference between overfitting and underfitting by relating training performance, validation performance, and the model's capacity.",
    "A student is comparing a simple model with a more flexible one. Define model capacity and explain why greater capacity does not automatically mean better generalization.",
    "Describe the evidence you would use to distinguish a model that has not learned the training pattern well from one that fits training details too closely.",
    "Explain why training and validation results should be interpreted together when discussing generalization, and state what each result can reveal.",
    # Application (5)
    "A medical classifier has 99% training accuracy and 76% validation accuracy. Explain what this gap suggests, what it does not prove, and how model complexity should be considered.",
    "A small dataset is available for a product-demand model. Recommend how to compare models of different complexity without assuming that the largest model will generalize best.",
    "A developer adds layers to a network and sees training loss fall while validation loss rises. Interpret the pattern and propose a response grounded in both forms of evidence.",
    "A baseline model performs poorly on both its training and validation sets. Explain what this pattern may indicate and how it differs from a model with excellent training performance but weak validation performance.",
    "A team must decide whether to regularize a flexible model. Explain which training and validation observations would support that decision and why complexity alone is insufficient.",
    # Scenario-based (5)
    "A speech model memorizes many training recordings but performs poorly on speakers it has never encountered. Analyze the likely generalization problem and distinguish it from underfitting.",
    "A forecasting model's training and validation errors are both high and close together. Discuss whether this is stronger evidence of underfitting or overfitting and justify your interpretation.",
    "A vision model becomes more complex and its training score improves, but performance on a held-out validation set gets worse. Explain the trade-off the team is observing.",
    "An analyst reports only the training score because it is the highest available metric. Explain why this is inadequate for judging generalization and what the validation result adds.",
    "A fraud detector performs well on familiar transactions but poorly after the customer population changes. Discuss the limitations of the training score and the evidence needed to assess generalization under this shift.",
    # Concept comparison (5)
    "Compare overfitting with underfitting using the expected relationship between training and validation errors. Explain how model capacity can contribute to each pattern.",
    "Compare a high-capacity model with a low-capacity model when training data is limited and noisy. Explain why neither capacity level guarantees better performance on unseen data.",
    "Distinguish fitting the training set from generalizing to a new sample. Include an example where the first looks successful but the second does not.",
    "Compare the evidence from a training score with evidence from a validation score. Explain why they answer different questions about a model.",
    "A model has lower training error than a simpler alternative but higher validation error. Compare the two models and justify which one is more promising for unseen data.",
    # Debugging (5)
    "A teammate labels a model as underfitting because its training accuracy is 98% and validation accuracy is 70%. Review the diagnosis and explain which pattern the results more strongly suggest.",
    "A code review finds that model complexity is increased after every run because the training score improved. Explain the methodological problem and propose a validation-based comparison.",
    "A report concludes that generalization is guaranteed because the training loss reached zero. Identify the unsupported inference and specify what independent evidence is missing.",
    "A student reverses the terms overfitting and underfitting when describing a large training-validation gap. Correct the explanation using the observed error pattern.",
    "A developer removes validation examples that the model predicts incorrectly and then reports a higher validation score. Explain why the revised score is not reliable evidence of generalization.",
    # Problem solving (5)
    "Design a fair experiment to compare three model capacities. State which data should measure training fit, which should guide selection, and how you would judge generalization.",
    "A model has high training error and high validation error. Outline a diagnostic plan to decide whether the architecture is too limited, the features are weak, or the data need review.",
    "A model's training score rises as complexity increases, while validation performance peaks and then declines. Describe how you would select a candidate and explain the reasoning.",
    "You are given training and validation learning curves for two models. Specify the pattern that would make you suspect overfitting and the pattern that would make you suspect underfitting.",
    "Plan a report for a model-development review that prevents a high training score from being presented as proof of real-world performance. Explain the evidence you would include.",
    # Result interpretation (5)
    "A model records 96% training accuracy and 95% validation accuracy across several runs. Interpret this evidence cautiously and explain what additional information is needed before claiming reliable generalization.",
    "The training loss decreases throughout fitting, while validation loss falls and later begins to rise. Explain what this trajectory may indicate and how it relates to model complexity.",
    "A simpler model has slightly worse training accuracy but better validation accuracy than a deeper model. Interpret the result and justify why training performance alone should not decide the comparison.",
    "A model's training and validation errors are both large, but the gap between them is small. Explain why this pattern does not match the usual signature of overfitting.",
    "A report shows a near-perfect training score but provides no held-out result. State what can be concluded, what remains unknown, and what evaluation is required.",
    # Statement evaluation (5)
    "Evaluate the claim: 'A model that fits every training example has learned the true relationship.' Explain the difference between memorizing observed cases and generalizing to new ones.",
    "Assess the statement: 'Adding parameters cannot hurt generalization because a more complex model can represent more patterns.' Include the role of validation evidence in your response.",
    "A student says, 'A large training-validation gap means underfitting.' Evaluate the statement and state the more appropriate interpretation.",
    "Evaluate the claim that the model with the highest training score should always be deployed. Explain why the validation result and the intended use matter.",
    "A colleague argues that similar training and validation scores prove a model will work for every future population. Explain what the scores support and what they cannot guarantee.",
],
"RC_01": [
    # Definition (5)
    "Define regression and classification by the meaning of their target variables, then explain how Logistic Regression produces a score that can be converted into a class decision.",
    "Explain why an integer-coded target is not automatically a continuous measurement. Include the role of Logistic Regression probabilities and a decision threshold in classification.",
    "Describe the difference between predicting a measured quantity and predicting a category. Explain where Logistic Regression fits and why its name can be misleading.",
    "A binary prediction system returns values between zero and one. Explain what those values represent in Logistic Regression and how a threshold turns a score into a label.",
    "Define a classification threshold and explain why a default value of 0.5 may be reasonable in some settings but is not universally optimal.",
    # Application (5)
    "A clinic predicts a patient's waiting time and separately flags whether urgent follow-up is needed. Explain how you would identify each target type, interpret Logistic Regression output, and choose a decision rule.",
    "A bank stores default-risk labels as 0 and 1. Explain why the storage format does not determine whether the task is regression or classification, and describe how probabilities become decisions.",
    "A delivery service estimates package weight and predicts whether a parcel will arrive late. Explain the modeling distinction and how you would evaluate a threshold for the late-delivery classifier.",
    "A screening team receives a probability score from Logistic Regression. Describe what the score means, how a class label is assigned, and which application costs should influence the threshold.",
    "A retailer predicts next week's revenue and also classifies whether demand will exceed a stock limit. Explain the different prediction targets and how a classification cutoff should be justified.",
    # Scenario-based (5)
    "A hospital uses a Logistic Regression model to estimate the probability of readmission. Explain why this is a classification workflow, how the final label is obtained, and how missed cases versus false alarms affect the cutoff.",
    "A fraud team sees predicted probabilities from a binary classifier and proposes a threshold of 0.5 for every transaction type. Discuss what the score means and how the decision threshold should be evaluated.",
    "An insurance dataset stores claim severity categories as 1, 2, and 3. Explain why the numbers alone do not settle the task type and how the team should define its prediction objective.",
    "A school predicts both exam marks and whether a learner needs an intervention. Explain how the target meanings differ and how a Logistic Regression score can support the second decision.",
    "A cybersecurity analyst wants to flag high-risk alerts and receives calibrated class probabilities. Explain how the threshold decision should account for false negatives, false positives, and the evaluation objective.",
    # Concept comparison (5)
    "Compare Linear Regression and Logistic Regression in terms of target type and output interpretation. Explain why a probability from the latter is not a continuous target measurement.",
    "Compare a numeric class code with a measured quantity. Give an example of each and explain how the distinction affects estimator choice and threshold-based decisions.",
    "Distinguish a model's predicted probability from its predicted class. Explain how changing a threshold can alter class decisions without changing the underlying probability scores.",
    "Compare using a fixed 0.5 cutoff with selecting a threshold on validation data for a stated cost or metric. Explain when the default may be acceptable and why it is not a universal optimum.",
    "A model outputs 0.82 for two different applications. Compare what the score means in each case and explain why the same probability need not imply the same action threshold.",
    # Debugging (5)
    "A teammate chooses regression because the target classes are encoded as 0 and 1. Identify the reasoning error and explain how the team should define the prediction task.",
    "A code review finds that a Logistic Regression probability is stored as if it were the measured value the system is trying to predict. Explain the distinction the implementation must preserve.",
    "A developer hard-codes 0.5 as the threshold because the classifier returns probabilities. Explain why this is not enough justification and outline a validation-based check.",
    "An analyst rounds every regression prediction to the nearest integer and claims the model has therefore become a classifier. Review the claim and explain what defines the target task.",
    "A screening system tunes its threshold repeatedly on the final test set until recall is acceptable. Identify the evaluation problem and describe the appropriate data split for threshold selection.",
    # Problem solving (5)
    "Design a workflow for a binary screening problem that separates target definition, probability estimation, threshold selection, and final evaluation. State which errors should influence the decision rule.",
    "A dataset contains a continuous measurement and a three-level category. Explain how you would define the two prediction tasks and what evidence would guide estimator and metric selection.",
    "A fraud model must prioritize recall while limiting false positives. Describe how candidate thresholds should be compared and why the default cutoff should not be assumed to be best.",
    "You receive class probabilities but no decision threshold. Outline the information you need from the application owner and how you would select and document a threshold without using the final test set.",
    "A team reports a probability score and a final class for each case. Propose checks that would confirm the score is being interpreted as class probability rather than as a continuous target measurement.",
    # Result interpretation (5)
    "A Logistic Regression model assigns a case a probability of 0.72 and uses a threshold of 0.60. Interpret the score and explain how the predicted class would change under a different threshold.",
    "A validation analysis shows that lowering a classifier's threshold increases recall but also increases false positives. Explain the trade-off and how the application objective should guide the choice.",
    "A spreadsheet stores a disease category as 0, 1, and 2. Interpret what this tells you about storage and what additional information is needed to determine the modeling target.",
    "A binary classifier's probability outputs are unchanged, but the team changes its cutoff from 0.5 to 0.3. Explain which part of the prediction pipeline changes and which part does not.",
    "A report lists accuracy, recall, precision, and the selected cutoff for an imbalanced screening task. Explain how these results can support threshold choice and why no single default is optimal in every setting.",
    # Statement evaluation (5)
    "Evaluate the claim: 'Anything stored as a number should be modeled with regression.' Explain how target meaning, not storage type alone, determines the task.",
    "Assess the statement: 'Logistic Regression predicts a continuous target because regression appears in its name.' Explain its usual classification role and what its probability output represents.",
    "Evaluate the claim that a 0.5 threshold is mathematically optimal for every binary classifier. Discuss error costs, class prevalence, validation objectives, and the limits of a default.",
    "A student says, 'Once a probability is calibrated, the 0.5 threshold must be the best choice.' Evaluate the statement and distinguish calibration from decision-making costs.",
    "A colleague argues that a probability of 0.51 must lead to the same action in a fraud system and a medical screening system. Explain why threshold policy depends on the application.",
],
"TV_01": [
    # Definition (5)
    "Define the roles of training, validation, and test data in a supervised-learning workflow. Explain which partition normally updates model weights and why their roles are not interchangeable.",
    "Explain how training data, validation data, and a final test set support different decisions during model development, including hyperparameter selection and final reporting.",
    "Describe the information flow in a model-development process from parameter fitting to model selection to final evaluation. State why the test set should remain separate from repeated tuning decisions.",
    "A student says that all held-out partitions serve the same purpose. Define training, validation, and test roles and explain what is lost when their uses are mixed.",
    "Explain why a validation score can guide development while a test score should be reserved for a final estimate after decisions are fixed.",
    # Application (5)
    "A team trains a neural network, compares several learning rates, and reports a final score. Assign the training, validation, and test roles to these actions and explain where weight updates occur.",
    "A developer uses validation loss for early stopping while the optimizer updates weights from training batches. Explain why this is a distinct workflow from fitting directly on validation data.",
    "A research group compares feature sets and model sizes before publishing a final performance estimate. Describe how it should use each partition and protect the final test set.",
    "A model is refitted on training plus validation data after its settings are selected. Explain when this can be reasonable and what independent data must remain untouched for final evaluation.",
    "A machine-learning team has one dataset and needs to reserve evidence for development and final evaluation. Explain a defensible split strategy and the role of each partition.",
    # Scenario-based (5)
    "During a training run, a developer calls backward on training loss and monitors validation loss after each epoch. Explain whether this matches the usual roles of the two partitions and why.",
    "A team repeatedly checks test accuracy after changing hyperparameters, then reports the best test score. Analyze why this procedure weakens the final evaluation and identify a better selection process.",
    "A dataset contains several records for each patient. Explain why splitting rows independently could leak patient-specific information and how group-level splitting supports a more credible test.",
    "An engineering team chooses a model checkpoint from the validation curve and then opens the test set once for reporting. Explain the information flow and why it is preferable to test-guided tuning.",
    "A colleague proposes using validation records for gradient updates because they are not part of the test set. Explain the problem with that proposal and how the training loop should be organized.",
    # Concept comparison (5)
    "Compare training-based weight fitting with validation-based model selection. Explain why both may influence the final model indirectly but only one is normally used for gradient updates.",
    "Compare a validation set with a test set in terms of when their results are consulted and what claims their scores can support.",
    "Distinguish hyperparameter tuning from final model evaluation. Explain how the choice of data partition changes the trustworthiness of the reported result.",
    "Compare a random row split with a group-based split when learners or patients contribute multiple records. Explain which split better addresses identity leakage and why.",
    "A team has training, validation, and test files of different sizes. Explain why file size alone does not determine which role a partition should serve.",
    # Debugging (5)
    "A training script computes gradients from validation batches and applies optimizer steps to the weights. Identify the methodological error and describe the expected validation workflow.",
    "A reviewer discovers that the final test score was used to select the best epoch across many runs. Explain why this contaminates the test result and how to correct the process.",
    "A project swaps the names of its validation and test files after model selection without changing how the data were used. Explain why labels in filenames do not restore the intended evaluation roles.",
    "A developer randomly splits repeated patient rows across train and test, then claims the test is independent. Diagnose the leakage risk and propose a group-aware alternative.",
    "A notebook uses the test set for early stopping because validation performance is noisy. Explain why this is still test-guided model development and what alternative should be considered.",
    # Problem solving (5)
    "Design an experiment with separate training, validation, and test partitions. Specify which actions may use each split and at what point the final test metric should be revealed.",
    "A dataset contains multiple visits per person and the goal is to estimate performance on unseen people. Propose a splitting procedure and explain how it prevents person-level leakage.",
    "You must compare five hyperparameter configurations and then report one final performance estimate. Describe the data flow that keeps model selection separate from final testing.",
    "A team wants to refit a selected model using more development data. Outline the conditions under which training plus validation can be combined and how final evaluation remains independent.",
    "Create a checklist for an experiment log that records how each split was used, when tuning stopped, and whether the final test set influenced any decision.",
    # Result interpretation (5)
    "A model has lower validation loss after an early-stopping checkpoint but a test score is reported only after the checkpoint is selected. Interpret the roles of the two metrics.",
    "A dashboard shows optimizer updates on training batches and a validation metric after each epoch. Explain what the dashboard establishes and what it does not establish about final test performance.",
    "A test score improves after the team changes features in response to an earlier test result. Explain why the new score is no longer a fully independent final estimate.",
    "A random split gives very high test performance, but several people appear in both training and test records. Interpret the result and explain the likely effect of the overlap.",
    "A final report contains training, validation, and test metrics but does not explain how each partition was used. State why the numbers are insufficient without the information-flow history.",
    # Statement evaluation (5)
    "Evaluate the claim: 'Any data not used in the current gradient step can be used interchangeably for validation or testing.' Explain why development feedback and final evaluation serve different roles.",
    "Assess the statement: 'The test set can be used repeatedly for tuning as long as the model never performs gradient updates on it.' Explain the broader risk of test-guided decisions.",
    "Evaluate the claim that training, validation, and test partitions are interchangeable if they come from the same population. Discuss the effect of their use on the meaning of a score.",
    "A student says, 'The largest partition should always be called the test set.' Evaluate the statement and explain why role is determined by the experimental procedure, not only by size.",
    "A colleague argues that a final model may use all available data and still report an unbiased test score from the same rows. Explain what must remain independent for a defensible evaluation.",
],
}

# All questions within a concept are deliberately eligible to reveal any of that
# concept's three taxonomy categories. This reduces deterministic question-to-label mapping.
DIFFICULTY_BY_TYPE_POSITION = {
    "definition": ["easy", "easy", "medium", "medium", "hard"],
    "application": ["easy", "easy", "medium", "medium", "hard"],
    "scenario_based": ["easy", "medium", "medium", "medium", "hard"],
    "concept_comparison": ["easy", "medium", "medium", "medium", "hard"],
    "debugging": ["easy", "medium", "medium", "medium", "hard"],
    "problem_solving": ["easy", "medium", "medium", "medium", "hard"],
    "result_interpretation": ["easy", "medium", "medium", "hard", "hard"],
    "statement_evaluation": ["easy", "medium", "medium", "hard", "hard"],
}

COGNITIVE_LEVEL_BY_DIFFICULTY = {
    "easy": ["understand", "apply"],
    "medium": ["apply", "analyze"],
    "hard": ["analyze", "evaluate"],
}
