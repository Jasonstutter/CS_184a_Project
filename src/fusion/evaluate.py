import numpy as np
import pandas as pd

from cnn_model.data import CANCER_CLASSES, CLASSES, SEED
from fusion.models import CONTROLS, FUSION, LABELS, METHODS

N_BOOT = 5000
METRICS = ["balanced_acc", "recall_SCC", "cancer_sensitivity", "cancer_specificity"]
# Every method's difference is also reported against each of these
REFERENCES = ["cnn_only", "metadata_only", "late_average_equal", "intermediate"]


def weighted_metrics(y, pred, w):
    '''Metrics where image i counts w[i] times (w[i] = how often its patient was drawn).'''
    recalls = [w[(y == c) & (pred == c)].sum() / w[y == c].sum() for c in range(len(CLASSES))]
    cancer_idx = [CLASSES.index(c) for c in CANCER_CLASSES]
    true_cancer = np.isin(y, cancer_idx)
    pred_cancer = np.isin(pred, cancer_idx)
    return {
        "balanced_acc": np.mean(recalls),
        "recall_SCC": recalls[CLASSES.index("SCC")],
        "cancer_sensitivity": w[true_cancer & pred_cancer].sum() / w[true_cancer].sum(),
        "cancer_specificity": w[~true_cancer & ~pred_cancer].sum() / w[~true_cancer].sum(),
    }


def bootstrap(preds):
    '''95% confidence intervals by resampling patients.

    preds has one row per image and one predicted-class column per method. Each round draws
    the patients with replacement (a patient's images are not independent) and recomputes
    every method's metrics on the same draw, so the difference between two methods gets its
    own interval. p is the share of rounds where the difference is <= 0.
    '''
    methods = [m for m in METHODS if m in preds.columns]
    y = preds["diagnostic"].map(CLASSES.index).to_numpy()
    pred = {m: preds[m].map(CLASSES.index).to_numpy() for m in methods}
    patient = pd.factorize(preds["patient_id"])[0]  # patient number (0, 1, 2, ...) of each image
    n_patients = patient.max() + 1

    estimate = {m: weighted_metrics(y, pred[m], np.ones(len(y))) for m in methods}
    draws = {m: [] for m in methods}
    rng = np.random.default_rng(SEED)
    for _ in range(N_BOOT):
        counts = rng.multinomial(n_patients, np.full(n_patients, 1 / n_patients))  # times each patient is drawn
        w = counts[patient]
        for m in methods:
            draws[m].append(weighted_metrics(y, pred[m], w))
    draws = {m: pd.DataFrame(draws[m]) for m in methods}

    rows = []
    for m in methods:
        for metric in METRICS:
            values = draws[m][metric]
            rows.append({"method": m, "metric": metric, "vs": "", "estimate": estimate[m][metric],
                         "ci_low": np.percentile(values, 2.5), "ci_high": np.percentile(values, 97.5),
                         "p": np.nan})
            for ref in REFERENCES:
                if ref == m or ref not in draws:
                    continue
                diff = values - draws[ref][metric]
                rows.append({"method": m, "metric": metric, "vs": ref,
                             "estimate": estimate[m][metric] - estimate[ref][metric],
                             "ci_low": np.percentile(diff, 2.5), "ci_high": np.percentile(diff, 97.5),
                             "p": np.mean(diff <= 0)})
    return pd.DataFrame(rows)


def plot_gains(ci, metric, vs, ax, xlabel):
    '''Each method's difference from `vs` with its 95% interval. Clear of the zero line = a real difference.'''
    rows = ci[(ci["metric"] == metric) & (ci["vs"] == vs)].set_index("method")
    for group, label in [(FUSION, "fusion"), (CONTROLS, "control")]:
        r = rows.loc[[m for m in group if m in rows.index]]
        errors = [r["estimate"] - r["ci_low"], r["ci_high"] - r["estimate"]]
        ax.errorbar(r["estimate"], [LABELS[m] for m in r.index], xerr=errors, fmt="o", capsize=4, label=label)
    ax.axvline(0, color="gray", linestyle="--")
    ax.invert_yaxis()  # first method at the top
    ax.set_xlabel(xlabel)
    ax.legend()
