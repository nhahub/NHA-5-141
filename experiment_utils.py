"""Small helpers shared by offline model-training scripts."""
from sklearn.base import clone
from sklearn.pipeline import Pipeline

from common import features


def unseen_candidate_pipeline(estimator):
    """Build an isolated classifier so transfer refits cannot mutate saved fits."""
    return Pipeline([("feat", features()), ("clf", clone(estimator))])
