import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

EPS = 1e-6  # probabilities are clipped to at least EPS before taking the log

# Every method we compare. The first two are the single models on their own (for reference).
METHODS = ["cnn_only", "metadata_only", "late_average_equal", "late_average", "late_stacking",
           "intermediate", "cnn_restacked", "embedding_only"]
FUSION = ["late_average_equal", "late_average", "late_stacking", "intermediate"]
# Controls: the same models without the metadata, to check the gain really comes from fusion
CONTROLS = ["cnn_only", "cnn_restacked", "embedding_only"]

LABELS = {
    "cnn_only": "CNN only",
    "metadata_only": "Metadata only",
    "late_average_equal": "Late: equal average",
    "late_average": "Late: weighted average",
    "late_stacking": "Late: stacking",
    "intermediate": "Intermediate",
    "cnn_restacked": "Control: CNN restacked",
    "embedding_only": "Control: embedding only",
}


def average(cnn_probs, meta_probs, w, rule="arithmetic"):
    '''Late fusion by averaging the two models' probabilities. w is the CNN's weight.'''
    if rule == "arithmetic":
        return w * cnn_probs + (1 - w) * meta_probs
    # geometric: average the log-probabilities, then rescale so each row sums to 1
    log_p = w * np.log(np.clip(cnn_probs, EPS, 1)) + (1 - w) * np.log(np.clip(meta_probs, EPS, 1))
    p = np.exp(log_p - log_p.max(axis=1, keepdims=True))
    return p / p.sum(axis=1, keepdims=True)


def make_features(method, inputs, d=None):
    '''The input matrix for one of the logistic regression methods.

    inputs has cnn_probs, meta_probs [N, 6], pca_scores (the CNN embedding after PCA) and
    meta_X (the encoded metadata features). d is how many PCA components to use.
    '''
    if method == "late_stacking":
        return np.log(np.clip(np.hstack([inputs["cnn_probs"], inputs["meta_probs"]]), EPS, 1))
    if method == "cnn_restacked":
        return np.log(np.clip(inputs["cnn_probs"], EPS, 1))

    pca_scores = inputs["pca_scores"][:, :d].astype(np.float64)
    if method == "intermediate":
        return np.hstack([pca_scores, inputs["meta_X"]])
    if method == "embedding_only":
        return pca_scores


def make_logreg(C):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=5000))


def predict(method, params, model, inputs):
    '''Class probabilities for one fusion method. model is None for the averaging methods.'''
    if model is None:
        return average(inputs["cnn_probs"], inputs["meta_probs"], params["w"], params["rule"])
    return model.predict_proba(make_features(method, inputs, params.get("d")))
