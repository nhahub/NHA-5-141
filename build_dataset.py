"""
build_dataset.py
Builds data/misconceptions.csv for the Adaptive Tutor diagnostic model.

Structure: TAXONOMY[label] = {concept, items:[{question, wrong:[...], correct:[...]}]}
 - label "correct" is NOT a misconception: it is assigned to every correct answer.
 - base_id groups an original answer with all its augmented variants
   (ALWAYS split by base_id, never by row, otherwise you leak into the test set).
 - source = "handwritten" or "augmented"
"""
import random
import pandas as pd

random.seed(42)

TAXONOMY = {
    "complexity_vs_generalization": {
        "concept": "Overfitting",
        "items": [
            {
                "question": "Does increasing model complexity always improve generalization? Explain.",
                "wrong": [
                    "Yes, a more complex model always learns more patterns so it generalizes better on new data.",
                    "Yes, adding more layers or parameters always gives better test performance.",
                    "Increasing complexity always reduces the error, so the model will generalize better.",
                    "Yes because a complex model captures every detail of the data which means better predictions on unseen data.",
                    "More parameters means the model is smarter so test accuracy will always go up.",
                ],
                "correct": [
                    "No, a more complex model may overfit the training data, so the training error drops but test error can rise.",
                    "Not always. Past some point extra complexity memorizes noise and generalization gets worse.",
                    "No. There is a trade-off between bias and variance, too much complexity causes high variance and overfitting.",
                    "No, complexity should match the data size; otherwise the model overfits and performs badly on unseen data.",
                ],
            },
            {
                "question": "A model has 99% training accuracy and 70% test accuracy. What is the problem and the fix?",
                "wrong": [
                    "The model is not complex enough, we should add more layers to improve it.",
                    "The model is too simple so we need more parameters to increase test accuracy.",
                    "It is great because the training accuracy is very high, a bigger model will fix the test accuracy.",
                    "Nothing is wrong, the model is learning well and more complexity will generalize better.",
                    "We should train longer and increase the model size until the test accuracy reaches 99% too.",
                ],
                "correct": [
                    "It is overfitting. Use regularization, more data, early stopping, or a simpler model.",
                    "The gap shows high variance, the model memorized training data. Reduce complexity or add dropout.",
                    "Overfitting: apply cross-validation, regularization and get more training data.",
                    "The model overfits the training set, so simplify it or use early stopping.",
                ],
            },
        ],
    },
    "k_effect_knn": {
        "concept": "KNN",
        "items": [
            {
                "question": "What happens to a KNN classifier when k is increased?",
                "wrong": [
                    "Increasing k always makes the model more accurate because it uses more neighbors.",
                    "A larger k always gives better accuracy since more data points vote.",
                    "The bigger the k the better the result, so we should use the largest k possible.",
                    "Higher k means more information so accuracy always improves.",
                    "When k increases the model becomes more precise and the error always decreases.",
                ],
                "correct": [
                    "A larger k smooths the decision boundary and reduces variance but can increase bias and underfit.",
                    "Small k overfits to noise, large k gives smoother boundaries; the best k is chosen with validation.",
                    "Increasing k makes the model simpler; too large k underfits and blurs class boundaries.",
                    "It trades variance for bias; we pick k by cross-validation, not by taking the biggest.",
                ],
            },
            {
                "question": "How should you choose k in KNN?",
                "wrong": [
                    "Choose the largest possible k because more neighbors always means higher accuracy.",
                    "Just use k equal to the number of training samples to get the best accuracy.",
                    "A bigger k is always better so we pick a very large number.",
                    "We should keep increasing k because accuracy never gets worse with more neighbors.",
                    "Use a high k since averaging more neighbors always improves the prediction.",
                ],
                "correct": [
                    "Try several values of k and select the one with the best validation score, usually an odd number for binary problems.",
                    "Use cross-validation to tune k, balancing overfitting for small k and underfitting for large k.",
                    "Plot validation error against k and choose the value where it is lowest.",
                    "Tune k on a validation set; k=1 overfits and a huge k underfits.",
                ],
            },
        ],
    },
    "pooling_function_confusion": {
        "concept": "CNN",
        "items": [
            {
                "question": "What is the primary purpose of MaxPooling in a CNN?",
                "wrong": [
                    "It increases the spatial resolution of the feature map.",
                    "MaxPooling makes the feature map bigger so the network sees more detail.",
                    "It upsamples the image to a higher resolution.",
                    "It adds more pixels to the feature map to improve resolution.",
                    "MaxPooling enlarges the output so the next layer gets more spatial information.",
                ],
                "correct": [
                    "It downsamples the feature map, reducing spatial size and computation while keeping the strongest activations.",
                    "MaxPooling reduces spatial dimensions and gives some translation invariance.",
                    "It shrinks the feature map by taking the maximum in each window, which reduces parameters.",
                    "It reduces resolution and keeps the most important features, which helps control overfitting.",
                ],
            },
            {
                "question": "A 32x32 feature map goes through 2x2 MaxPooling with stride 2. What is the output size and why?",
                "wrong": [
                    "The output becomes 64x64 because pooling increases the resolution.",
                    "It becomes larger, 64x64, since max pooling adds more spatial detail.",
                    "The size stays 32x32 but with higher resolution because pooling improves detail.",
                    "Pooling doubles the spatial size so the output is 64x64.",
                    "The output is bigger than the input because pooling increases resolution of the features.",
                ],
                "correct": [
                    "16x16, because 2x2 pooling with stride 2 halves each spatial dimension.",
                    "The output is 16x16; pooling downsamples by taking the max of each 2x2 window.",
                    "It becomes 16x16, the height and width are halved.",
                    "16x16. Pooling reduces the spatial size by a factor of two.",
                ],
            },
        ],
    },
    "backprop_vs_forward": {
        "concept": "Neural Networks",
        "items": [
            {
                "question": "What is the difference between forward propagation and backpropagation?",
                "wrong": [
                    "They are the same thing, both just pass data through the network.",
                    "Backpropagation is just forward propagation run again to get the output.",
                    "Backpropagation is the same as forward propagation, it computes the prediction from the input.",
                    "Both do the same process, backpropagation is only another name for forward pass.",
                    "Backpropagation sends the input forward through the layers to compute the output, like forward propagation.",
                ],
                "correct": [
                    "Forward propagation computes predictions from inputs; backpropagation computes gradients of the loss to update weights.",
                    "Forward pass produces the output and loss, the backward pass uses the chain rule to get gradients.",
                    "Backpropagation propagates the error backward and calculates gradients for each weight, unlike the forward pass.",
                    "Forward is for prediction, backprop is for learning by computing gradients with the chain rule.",
                ],
            },
            {
                "question": "Which step of training computes the gradients of the loss with respect to the weights?",
                "wrong": [
                    "Forward propagation computes the gradients while passing data through the layers.",
                    "The forward pass, because it goes through all the weights.",
                    "Forward propagation, it is the same as backpropagation in the end.",
                    "Both are the same so the forward pass calculates the gradients too.",
                    "The forward propagation step updates the weights and finds the gradients.",
                ],
                "correct": [
                    "Backpropagation computes the gradients using the chain rule.",
                    "The backward pass calculates the gradient of the loss for each weight.",
                    "Backprop, then an optimizer like SGD uses those gradients to update the weights.",
                    "It is backpropagation; the forward pass only computes the outputs and the loss.",
                ],
            },
        ],
    },
    "regression_vs_classification": {
        "concept": "Logistic Regression",
        "items": [
            {
                "question": "What does Logistic Regression predict?",
                "wrong": [
                    "It predicts continuous values like house prices, because it has regression in its name.",
                    "Logistic regression predicts a continuous numeric value.",
                    "It is a regression algorithm so it outputs a real number like the price or temperature.",
                    "Logistic regression is used to predict continuous targets such as salary.",
                    "Since it is regression, it predicts continuous values on any range.",
                ],
                "correct": [
                    "It is a classification algorithm that outputs a probability using the sigmoid, then a class label.",
                    "Logistic regression predicts the probability of a class, mostly binary classification.",
                    "Despite the name it classifies; it applies a sigmoid to a linear combination to give class probabilities.",
                    "It predicts categorical outcomes by estimating probabilities between 0 and 1.",
                ],
            },
            {
                "question": "Is Logistic Regression suitable for predicting house prices? Why or why not?",
                "wrong": [
                    "Yes, logistic regression predicts continuous values, so it is perfect for house prices.",
                    "Yes, because it is a regression model it can predict prices.",
                    "Yes it is suitable as it outputs continuous numbers.",
                    "Sure, logistic regression is regression so it predicts real values like price.",
                    "Yes, it predicts continuous values like linear regression but with a curve.",
                ],
                "correct": [
                    "No, it outputs class probabilities for classification; use linear regression for house prices.",
                    "No. Logistic regression is for classification, house price is a continuous target.",
                    "Not suitable, because its sigmoid output is between 0 and 1 for classes; use linear regression instead.",
                    "No, price prediction is a regression task and logistic regression is a classifier.",
                ],
            },
        ],
    },
    "margin_vs_memorization": {
        "concept": "SVM",
        "items": [
            {
                "question": "What does a large margin mean in an SVM?",
                "wrong": [
                    "A larger margin means the SVM memorized the training data.",
                    "Large margin means the model is overfitting the training set.",
                    "The bigger the margin the more the model memorizes the training data.",
                    "A wide margin means the model fits the training points too closely.",
                    "Large margin is bad because it means the SVM is just remembering the training samples.",
                ],
                "correct": [
                    "A larger margin means a bigger separation between classes, which usually improves generalization.",
                    "Maximizing the margin gives a more robust boundary and lower risk of overfitting.",
                    "A large margin means the decision boundary is far from the nearest points, leading to better generalization.",
                    "It gives a more stable boundary; very small margins are what cause overfitting.",
                ],
            },
            {
                "question": "Why does SVM try to maximize the margin?",
                "wrong": [
                    "To memorize the training data perfectly.",
                    "Because a bigger margin lets the model memorize every training point.",
                    "To fit the training data as closely as possible, which is memorization.",
                    "Maximizing margin makes the SVM store the training examples so it overfits more.",
                    "So the model remembers the training data without any errors.",
                ],
                "correct": [
                    "To get better generalization by placing the boundary as far as possible from both classes.",
                    "A max margin boundary is more robust to noise and new data.",
                    "To reduce overfitting and improve performance on unseen points.",
                    "It chooses the hyperplane with the largest separation, which improves generalization.",
                ],
            },
        ],
    },
    "loss_vs_accuracy": {
        "concept": "Training Metrics",
        "items": [
            {
                "question": "If training loss decreases, does that mean the model's accuracy on new data is improving?",
                "wrong": [
                    "Yes, lower training loss means higher accuracy of the model.",
                    "Yes, loss and accuracy are the same, so lower loss means better accuracy everywhere.",
                    "Loss going down means the model accuracy is going up on test data too.",
                    "Yes, a smaller loss always means the model is more accurate.",
                    "Training loss is just the error rate, so lower loss equals higher accuracy.",
                ],
                "correct": [
                    "Not necessarily. Training loss can drop while validation loss rises because of overfitting.",
                    "No, loss and accuracy are different metrics, check validation performance.",
                    "Not always; training loss measures fit to training data, not generalization.",
                    "Loss is a differentiable objective and accuracy is a separate metric, so compare validation curves.",
                ],
            },
            {
                "question": "What is the difference between loss and accuracy?",
                "wrong": [
                    "They are the same thing, loss is just 100 minus accuracy.",
                    "Loss is the percentage of wrong predictions, same as accuracy but inverted.",
                    "Loss and accuracy measure the same thing, the model's correctness.",
                    "Accuracy is just the loss expressed in percent.",
                    "Loss equals error rate so they always move together.",
                ],
                "correct": [
                    "Loss is the value the optimizer minimizes, such as cross-entropy, while accuracy is the fraction of correct predictions.",
                    "Loss is a continuous measure used for training, accuracy is a discrete metric for evaluation.",
                    "Loss measures how confident and wrong predictions are, accuracy only counts correct labels.",
                    "They are different: loss guides gradient descent, accuracy reports performance.",
                ],
            },
        ],
    },
    "learning_rate_gd": {
        "concept": "Gradient Descent",
        "items": [
            {
                "question": "What happens if the learning rate is set very high in gradient descent?",
                "wrong": [
                    "The model learns faster and reaches the minimum quickly, so a higher learning rate is always better.",
                    "A high learning rate makes the training converge faster with no downside.",
                    "Higher learning rate means the weights are more accurate.",
                    "The bigger the learning rate the quicker it finds the best solution.",
                    "It just speeds up training, the loss will still decrease smoothly.",
                ],
                "correct": [
                    "The updates overshoot the minimum, so the loss may oscillate or diverge.",
                    "Too high a learning rate makes training unstable and can diverge.",
                    "Steps become too large and jump over the minimum, so the loss fails to converge.",
                    "It can cause the loss to bounce around or explode instead of decreasing.",
                ],
            },
            {
                "question": "What does the learning rate control in gradient descent?",
                "wrong": [
                    "It controls how many epochs the model trains.",
                    "The learning rate is the number of training samples used in each step.",
                    "It decides how accurate the model is at the end of training.",
                    "Learning rate is the batch size that the optimizer uses.",
                    "It sets the number of layers that learn during training.",
                ],
                "correct": [
                    "It controls the step size of the weight updates along the gradient.",
                    "The learning rate scales the gradient to decide how far weights move each update.",
                    "It is the step size: small means slow learning, large means risk of overshooting.",
                    "It determines how big each parameter update is in the direction of the negative gradient.",
                ],
            },
        ],
    },
    "conv_vs_pool": {
        "concept": "CNN",
        "items": [
            {
                "question": "What is the difference between a convolution layer and a pooling layer?",
                "wrong": [
                    "They do the same thing, both just reduce the size of the image.",
                    "Convolution layers reduce the image size like pooling and have no learnable weights.",
                    "Pooling layers learn the filters that detect edges, while convolution just downsamples.",
                    "Both layers extract features using learnable filters.",
                    "Convolution is a type of pooling that picks the maximum value.",
                ],
                "correct": [
                    "Convolution applies learnable filters to extract features, while pooling downsamples without learnable parameters.",
                    "Convolution detects patterns such as edges with trainable kernels, pooling just summarizes regions with max or average.",
                    "Conv layers have weights that are learned; pooling layers have none and reduce spatial size.",
                    "Convolution creates feature maps, pooling reduces their size.",
                ],
            },
            {
                "question": "Which layer in a CNN contains the learnable filters that detect edges?",
                "wrong": [
                    "The pooling layer learns the filters that detect edges.",
                    "MaxPooling layer, because it picks the strongest edge.",
                    "Pooling layers hold the kernels and learn the edges.",
                    "The pooling layer, since it extracts the features from the image.",
                    "It is the pooling layer that has trainable filters.",
                ],
                "correct": [
                    "The convolution layer, where kernels are learned.",
                    "Convolutional layers contain the trainable filters that respond to edges.",
                    "It is the convolution layer; pooling has no learnable weights.",
                    "Conv layers learn kernels such as edge detectors.",
                ],
            },
        ],
    },
}

# ---- light, label-preserving augmentation (style variation only) ----
PREFIX = ["", "", "I think ", "Maybe ", "I believe ", "In my opinion, ", "Because of that, ", "Honestly ", "From what I studied, "]
SUFFIX = ["", "", "", " I am not 100% sure.", " That is my answer.", " I studied this yesterday."]


def lower_first(s: str) -> str:
    return s[0].lower() + s[1:] if s and not s[:2].isupper() else s


def augment(text: str) -> str:
    p, s = random.choice(PREFIX), random.choice(SUFFIX)
    body = lower_first(text) if p else text
    if random.random() < 0.15:  # mild typo noise: drop one vowel
        i = random.choice([k for k, c in enumerate(body) if c in "aeiou"])
        body = body[:i] + body[i + 1:]
    return f"{p}{body}{s}"


def build(n_aug: int = 3) -> pd.DataFrame:
    rows, base_id = [], 0
    for label, spec in TAXONOMY.items():
        for qi, item in enumerate(spec["items"]):
            reference = item["correct"][0]
            for kind, answers in (("wrong", item["wrong"]), ("correct", item["correct"])):
                y = label if kind == "wrong" else "correct"
                for ans in answers:
                    base_id += 1
                    variants = [("handwritten", ans)] + [("augmented", augment(ans)) for _ in range(n_aug)]
                    for src, text in variants:
                        rows.append(dict(
                            base_id=base_id, concept=spec["concept"], question_id=f"{label}_q{qi+1}",
                            question=item["question"], correct_answer=reference,
                            student_answer=text, label=y, source=src,
                        ))
    df = pd.DataFrame(rows).drop_duplicates(subset=["student_answer", "question_id"]).reset_index(drop=True)
    return df


if __name__ == "__main__":
    df = build()
    df.to_csv("data/misconceptions.csv", index=False)
    print(df.shape)
    print(df.label.value_counts())
    print(df.source.value_counts())
