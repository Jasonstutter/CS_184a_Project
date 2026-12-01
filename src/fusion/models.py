"""The fusion models' building blocks (see fusion.train for how they are tuned and fit).

They live in their own module, not in train.py, so that models saved by `python -m fusion.train`
pickle as fusion.models.<Class> and can be loaded anywhere (e.g. project.ipynb).

Feature matrices (built by fusion.train.fold_features):
  "probs":        [p_cnn (6) | p_meta (6)]
  "intermediate": [embedding PCA scores (PCA_MAX) | encoded metadata (n_meta)]
"""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from cnn_model.data import CLASSES

N_CLASSES = len(CLASSES)
EPS = 1e-6     # probabilities are clipped to [EPS, 1] before taking logs
PCA_MAX = 128  # embedding PCA components computed; intermediate fusion uses the first d


class WeightedAverage(ClassifierMixin, BaseEstimator):
    """Late fusion by averaging. X = [p_cnn | p_meta]; w is the CNN's weight. Nothing to fit.

    arithmetic: w * p_cnn + (1 - w) * p_meta
    geometric:  exp(w * log p_cnn + (1 - w) * log p_meta), renormalized (a product of experts;
                with w = 0.5 it is Bayes' rule if the image and metadata were independent given
                the diagnosis and the class prior were uniform)
    """

    def __init__(self, w=0.5, rule="arithmetic"):
        self.w = w
        self.rule = rule

    def fit(self, X, y=None):
        self.classes_ = np.arange(N_CLASSES)
        return self

    def predict_proba(self, X):
        cnn, meta = X[:, :N_CLASSES], X[:, N_CLASSES:2 * N_CLASSES]
        if self.rule == "arithmetic":
            return self.w * cnn + (1 - self.w) * meta
        if self.rule == "geometric":
            log_p = self.w * np.log(np.clip(cnn, EPS, 1)) + (1 - self.w) * np.log(np.clip(meta, EPS, 1))
            p = np.exp(log_p - log_p.max(1, keepdims=True))
            return p / p.sum(1, keepdims=True)
        raise ValueError(f"unknown rule {self.rule!r}")

    def predict(self, X):
        return self.predict_proba(X).argmax(1)


class LogProbs(TransformerMixin, BaseEstimator):
    """Stacking input: log of the chosen models' probabilities ("cnn", "meta")."""

    def __init__(self, models=("cnn", "meta")):
        self.models = models

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        blocks = {"cnn": X[:, :N_CLASSES], "meta": X[:, N_CLASSES:2 * N_CLASSES]}
        return np.log(np.clip(np.hstack([blocks[m] for m in self.models]), EPS, 1))


class IntermediateColumns(TransformerMixin, BaseEstimator):
    """Intermediate input: the first d embedding PCA scores, plus the metadata if use_meta."""

    def __init__(self, d=32, use_meta=True):
        self.d = d
        self.use_meta = use_meta

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        parts = [X[:, :self.d]] + ([X[:, PCA_MAX:]] if self.use_meta else [])
        return np.hstack(parts)


def logreg():
    """Multinomial L2 Logistic Regression; balanced class weights like every other stage."""
    return LogisticRegression(class_weight="balanced", max_iter=5000)


def stacking(models=("cnn", "meta")):
    """Late fusion: Logistic Regression on the base models' log-probabilities."""
    return Pipeline([("logp", LogProbs(models)), ("scale", StandardScaler()), ("lr", logreg())])


def intermediate(use_meta=True):
    """Intermediate fusion: Logistic Regression on [embedding PCA (first d) | metadata]."""
    return Pipeline([("select", IntermediateColumns(use_meta=use_meta)), ("scale", StandardScaler()),
                     ("lr", logreg())])
