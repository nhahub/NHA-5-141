import numpy as np
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline

from common import features
from experiment_utils import unseen_candidate_pipeline


def test_unseen_transfer_refit_does_not_mutate_selected_candidate_estimator():
    texts = [
        "gradient descends by reducing loss",
        "gradient moves weights toward lower loss",
        "pooling downsamples feature maps",
        "pooling selects maximum activations",
        "larger k smooths knn decision boundary",
        "larger k uses more neighbors for voting",
    ]
    labels = np.array(["gd", "gd", "cnn", "cnn", "knn", "knn"])
    selected = LinearSVC(class_weight="balanced")
    selected_pipeline = Pipeline([
        ("feat", features()), ("clf", selected)
    ])
    selected_pipeline.fit(texts, labels)
    before = selected_pipeline.predict(texts[:2]).copy()

    transfer = unseen_candidate_pipeline(selected)
    assert transfer.named_steps["clf"] is not selected
    transfer.fit(texts[2:], labels[2:])

    assert np.array_equal(selected_pipeline.predict(texts[:2]), before)
