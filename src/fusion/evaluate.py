"""Confidence intervals for the pooled out-of-fold results: a paired, patient-level bootstrap.

    from fusion.evaluate import load_oof_table, bootstrap

    preds = load_oof_table()     # one row per image, one predicted-class column per method
    ci = bootstrap(preds)        # long table: method, metric, vs, estimate, ci_low, ci_high, p

How it works. All methods' predictions are for the same 2,298 images. One bootstrap replicate
draws the 1,373 PATIENTS with replacement (a patient's images are correlated, and the folds were
grouped by patient, so the patient is the independent unit) and recomputes every metric for
every method on that same draw. Repeating this N_BOOT times gives:
  - a 95% percentile interval for each method's metric, and
  - a PAIRED interval for the difference between two methods (same draw for both), which is far
    tighter than comparing two separate intervals, plus p = the share of replicates where the
    difference is <= 0 (a one-sided bootstrap p-value for "method beats the reference").

What it does not cover: the randomness of training itself (another seed, another split would
give slightly different models). The intervals are for "these trained models, on new patients
like these". The per-fold spread in comparison.csv is the rough check on training variation.

Metrics are the count-based ones from compute_metrics (balanced accuracy, per-class recall,
cancer sensitivity / specificity), so each replicate is a single matrix product.
"""

import numpy as np
import pandas as pd

from cnn_model.data import CANCER_CLASSES, CLASSES, ROOT, SEED

FUSION_DIR = ROOT / "results" / "fusion"
N_BOOT = 5000
METRICS = ["balanced_acc", "recall_SCC", "cancer_sensitivity", "cancer_specificity"]
# Differences are reported against each of these: the two single models, the simplest fusion
# (is anything better than an untuned average?) and intermediate fusion (late vs intermediate).
REFERENCES = ["cnn_only", "metadata_only", "late_average_equal", "intermediate"]

_CANCER = np.isin(np.arange(len(CLASSES)), [CLASSES.index(c) for c in CANCER_CLASSES])


def load_oof_table(fusion_dir=FUSION_DIR, methods=None) -> pd.DataFrame:
    """img_id, patient_id, diagnostic, fold, then one column per method holding its predicted
    class name, from each method's oof_predictions.csv."""
    methods = methods or sorted(p.name for p in fusion_dir.iterdir() if (p / "oof_predictions.csv").exists())
    table = None
    for name in methods:
        oof = pd.read_csv(fusion_dir / name / "oof_predictions.csv")
        part = oof[["img_id", "patient_id", "diagnostic", "fold", "pred"]].rename(columns={"pred": name})
        table = part if table is None else table.merge(part, on=["img_id", "patient_id", "diagnostic", "fold"],
                                                       validate="one_to_one")
    return table


def _per_patient_counts(preds: pd.DataFrame, methods):
    """Counts per patient that every metric is built from.

    n:    [P, 6]          images of each true class
    hits: {method: [P, 8]} correct images of each true class, then cancers called a cancer,
                           then non-cancers called a non-cancer
    """
    patient = pd.factorize(preds["patient_id"])[0]
    n_patients = patient.max() + 1
    y = preds["diagnostic"].map(CLASSES.index).to_numpy()

    def per_patient(values):  # values [n_images, k] -> summed per patient [P, k]
        out = np.zeros((n_patients, values.shape[1]))
        np.add.at(out, patient, values)
        return out

    onehot = np.eye(len(CLASSES))[y]
    n = per_patient(onehot)
    hits = {}
    for name in methods:
        pred = preds[name].map(CLASSES.index).to_numpy()
        correct = onehot * (pred == y)[:, None]
        cancer_hit = (_CANCER[y] & _CANCER[pred])[:, None]
        benign_hit = (~_CANCER[y] & ~_CANCER[pred])[:, None]
        hits[name] = per_patient(np.hstack([correct, cancer_hit, benign_hit]))
    return n, hits


def _metrics_from_counts(n, h) -> dict:
    """n [B, 6] and h [B, 8] summed counts -> each metric as a [B] array."""
    with np.errstate(invalid="ignore", divide="ignore"):
        recall = h[:, :6] / n
        return {
            "balanced_acc": np.nanmean(recall, axis=1),
            "recall_SCC": recall[:, CLASSES.index("SCC")],
            "cancer_sensitivity": h[:, 6] / n[:, _CANCER].sum(1),
            "cancer_specificity": h[:, 7] / n[:, ~_CANCER].sum(1),
        }


def bootstrap(preds: pd.DataFrame, methods=None, references=REFERENCES, n_boot=N_BOOT, seed=SEED,
              level=0.95) -> pd.DataFrame:
    """Paired patient-level bootstrap (see the module docstring).

    Returns one row per (method, metric, vs): vs is "" for the metric itself, or a reference
    method for the difference method - reference. Columns: estimate (on the real data),
    ci_low, ci_high, and p (share of replicates with difference <= 0; only for differences).
    """
    fixed = {"img_id", "patient_id", "diagnostic", "fold"}
    methods = methods or [c for c in preds.columns if c not in fixed]
    n, hits = _per_patient_counts(preds, methods)
    n_patients = n.shape[0]

    rng = np.random.default_rng(seed)
    weights = rng.multinomial(n_patients, np.full(n_patients, 1 / n_patients), size=n_boot)  # [B, P]
    point = {m: _metrics_from_counts(n.sum(0, keepdims=True), h.sum(0, keepdims=True)) for m, h in hits.items()}
    boot_n = weights @ n
    boot = {m: _metrics_from_counts(boot_n, weights @ h) for m, h in hits.items()}

    lo, hi = 100 * (1 - level) / 2, 100 * (1 + level) / 2
    rows = []
    for m in methods:
        for metric in METRICS:
            draws = boot[m][metric]
            rows.append({"method": m, "metric": metric, "vs": "", "estimate": point[m][metric][0],
                         "ci_low": np.nanpercentile(draws, lo), "ci_high": np.nanpercentile(draws, hi),
                         "p": np.nan})
            for ref in references:
                if ref == m or ref not in boot:
                    continue
                diff = draws - boot[ref][metric]
                rows.append({"method": m, "metric": metric, "vs": ref,
                             "estimate": point[m][metric][0] - point[ref][metric][0],
                             "ci_low": np.nanpercentile(diff, lo), "ci_high": np.nanpercentile(diff, hi),
                             "p": float(np.mean(diff <= 0))})
    return pd.DataFrame(rows)
