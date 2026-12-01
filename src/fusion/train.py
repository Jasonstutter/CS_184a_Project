"""Fusion stage: combine the CNN (images) and the metadata model (clinical features).

    python -m fusion.train             # all 5 folds, about 4 min on a laptop CPU
    python -m fusion.train --folds 0   # quick check on one fold

Two kinds of fusion, plus controls (all in METHODS):

  Late fusion: combine the two models' class probabilities.
    late_average_equal  mean of the two probability vectors; nothing is fit
    late_average        weighted mean p = w * p_cnn + (1 - w) * p_meta, arithmetic or geometric
                        (geometric = average the log-probabilities, then renormalize); w and the
                        rule are tuned on val
    late_stacking       Logistic Regression on the 12 log-probabilities

  Intermediate fusion: combine features before classifying.
    intermediate        Logistic Regression on the CNN's 2048-d embedding, reduced with PCA,
                        concatenated with the encoded metadata features

  Controls (is any gain from fusion, or just from refitting on val?):
    cnn_only, metadata_only   the base models' own probabilities, unchanged
    cnn_restacked             late_stacking with only the CNN's 6 probabilities
    embedding_only            intermediate without the metadata features

Protocol, per outer test fold k (the base models' own train/val/test split):
  - Every fusion model is fit on the val rows only. The CNN trained on the train rows, so its
    probabilities and embeddings there are overconfident (about 0.9 train accuracy vs 0.7 val);
    a model fit on them would learn to over-trust the image.
  - Hyperparameters are chosen by cross-validation inside val (StratifiedGroupKFold by patient,
    repeated with INNER_REPEATS seeds), scoring the pooled balanced accuracy. Ties go to the
    first setting in the grid, which is the most regularized one.
  - The chosen setting is refit on all val rows and scored on the test fold (reported only,
    never used for any choice).
  - The embedding PCA is fit on the train rows' embeddings (it uses no labels, and 1,470 rows
    give more stable directions than 368). Everything is per fold: each fold has its own CNN.

Outputs (results/fusion/, gitignored):
  <method>/fold{k}_outputs.npz   img_id, split, label, probs [N,6] for every image (same format
                                 as the other stages)
  <method>/oof_predictions.csv   each image's test-fold prediction
  comparison.csv                 method x fold: chosen params, inner-CV val score, test metrics
  metrics.json                   per method: per-fold and pooled out-of-fold test metrics
  bootstrap.csv                  95% patient-level bootstrap intervals for each method's metrics
                                 and for its differences from the reference methods
                                 (fusion/evaluate.py)
plus models/fusion_fold0.joblib (FINAL_MODEL_PATH): fold 0's fitted fusion models, the embedding
PCA and the metadata preprocessor, for project.ipynb.
"""

import argparse
import json
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import ParameterGrid, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from cnn_model.data import CLASSES, N_FOLDS, ROOT, SEED
from cnn_model.train import compute_metrics
from fusion.data import load_fold
from fusion.evaluate import bootstrap, load_oof_table
from fusion.models import N_CLASSES, PCA_MAX, WeightedAverage, intermediate, stacking
from metadata_model.data import load_metadata
from metadata_model.train import flat

OUT_DIR = ROOT / "results" / "fusion"
MODEL_DIR = ROOT / "models"
FINAL_MODEL_PATH = MODEL_DIR / "fusion_fold0.joblib"

INNER_SPLITS = 5      # cross-validation folds inside val
INNER_REPEATS = 3     # with different shuffles, pooled, so tuning on 368 rows is less noisy

C_GRID = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]      # smaller C = stronger regularization
D_GRID = [8, 16, 32, 64, 128]                           # embedding PCA components
W_GRID = sorted(np.round(np.linspace(0, 1, 21), 2).tolist(), key=lambda w: abs(w - 0.5))  # ties -> 0.5

# name: (feature matrix, estimator, hyperparameter grid); the models are in fusion/models.py
METHODS = {
    "cnn_only":           ("probs", WeightedAverage(w=1.0), {}),
    "metadata_only":      ("probs", WeightedAverage(w=0.0), {}),
    "late_average_equal": ("probs", WeightedAverage(w=0.5), {}),
    "late_average":       ("probs", WeightedAverage(), {"rule": ["arithmetic", "geometric"], "w": W_GRID}),
    "late_stacking":      ("probs", stacking(), {"lr__C": C_GRID}),
    "intermediate":       ("intermediate", intermediate(), {"lr__C": C_GRID, "select__d": D_GRID}),
    "cnn_restacked":      ("probs", stacking(("cnn",)), {"lr__C": C_GRID}),
    "embedding_only":     ("intermediate", intermediate(use_meta=False), {"lr__C": C_GRID, "select__d": D_GRID}),
}
MAIN_METHODS = ["late_average_equal", "late_average", "late_stacking", "intermediate"]


# ---------------------------------------------------------------------------------------------
# Tuning and the CV loop
# ---------------------------------------------------------------------------------------------

def fold_features(fd):
    """The two feature matrices for every row of fold fd, plus the fitted embedding PCA."""
    pca = Pipeline([("scale", StandardScaler()), ("pca", PCA(PCA_MAX, random_state=SEED))])
    pca.fit(fd.embeddings[fd.is_train])
    return {
        "probs": np.hstack([fd.cnn_probs, fd.meta_probs]),
        "intermediate": np.hstack([pca.transform(fd.embeddings), fd.meta_X]),
    }, pca


def inner_cv_score(estimator, X, y, groups) -> float:
    """Balanced accuracy of patient-grouped CV inside val, pooled over INNER_REPEATS shuffles."""
    scores = []
    for r in range(INNER_REPEATS):
        probs = np.zeros((len(y), N_CLASSES))
        cv = StratifiedGroupKFold(INNER_SPLITS, shuffle=True, random_state=SEED + r)
        for fit_idx, pred_idx in cv.split(X, y, groups):
            model = clone(estimator).fit(X[fit_idx], y[fit_idx])
            probs[pred_idx] = model.predict_proba(X[pred_idx])
        scores.append(balanced_accuracy_score(y, probs.argmax(1)))
    return float(np.mean(scores))


def tune(estimator, grid, X, y, groups):
    """Best grid setting by inner_cv_score (first one wins ties). Returns (params, score)."""
    best = ({}, -np.inf)
    for params in ParameterGrid(grid):
        score = inner_cv_score(clone(estimator).set_params(**params), X, y, groups)
        if score > best[1]:
            best = (params, score)
    return best


def run_cv(folds=range(N_FOLDS), methods=tuple(METHODS), verbose=True):
    """Fit every method on every fold's val rows.

    Returns (comparison, runs): comparison has one row per method x fold; runs[(method, k)]
    holds the fitted model, the fold data and the model's probabilities for every row.
    """
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    warnings.filterwarnings("ignore", message="The least populated class")  # MEL is rare in val
    meta = load_metadata()
    rows, runs = [], {}
    for k in folds:
        fd = load_fold(k, meta)
        features, pca = fold_features(fd)
        val, test = fd.is_val, fd.is_test
        if verbose:
            print(f"=== Fold {k}: fit on val {val.sum()}, score on test {test.sum()} ===")
        for name in methods:
            t0 = time.time()
            kind, estimator, grid = METHODS[name]
            X = features[kind]
            params, cv_score = tune(estimator, grid, X[val], fd.y[val], fd.patient_id[val])
            model = clone(estimator).set_params(**params).fit(X[val], fd.y[val])
            probs = model.predict_proba(X)
            metrics = compute_metrics(fd.y[test], probs[test])
            rows.append({"method": name, "fold": k, "params": json.dumps(params),
                         "val_cv_balanced_acc": cv_score, **flat("test", metrics)})
            runs[name, k] = {"model": model, "kind": kind, "params": params, "fd": fd, "pca": pca,
                             "probs": probs}
            if verbose:
                print(f"  {name:<19} val CV bal acc {cv_score:.3f}  test bal acc "
                      f"{metrics['balanced_acc']:.3f}  SCC recall {metrics['recall']['SCC']:.2f}  "
                      f"({time.time() - t0:.1f} s)  {params}")
    return pd.DataFrame(rows), runs


def oof_predictions(runs: dict, name: str) -> pd.DataFrame:
    """Each image's prediction from the fold whose test set held it."""
    parts = []
    for (method, k), run in sorted(runs.items(), key=lambda kv: kv[0][1]):
        if method != name:
            continue
        fd, test = run["fd"], run["fd"].is_test
        oof = pd.DataFrame({"img_id": fd.img_id[test], "patient_id": fd.patient_id[test],
                            "diagnostic": [CLASSES[i] for i in fd.y[test]], "fold": k})
        oof[[f"prob_{c}" for c in CLASSES]] = run["probs"][test]
        oof["pred"] = [CLASSES[i] for i in run["probs"][test].argmax(1)]
        parts.append(oof)
    return pd.concat(parts, ignore_index=True)


def summarize(comparison: pd.DataFrame, oof_metrics: dict) -> pd.DataFrame:
    """One row per method: pooled out-of-fold test metrics and the per-fold spread."""
    per_fold = comparison.groupby("method")["test_balanced_acc"].agg(["mean", "std"])
    rows = []
    for name, m in oof_metrics.items():
        rows.append({"method": name, "balanced_acc": m["balanced_acc"], "macro_f1": m["macro_f1"],
                     "cancer_sens": m["cancer_sensitivity"], "cancer_spec": m["cancer_specificity"],
                     **{f"recall_{c}": m["recall"][c] for c in CLASSES},
                     "fold_bal_acc_mean": per_fold.loc[name, "mean"],
                     "fold_bal_acc_std": per_fold.loc[name, "std"]})
    return pd.DataFrame(rows).set_index("method")


def export(comparison: pd.DataFrame, runs: dict, out_dir: Path = OUT_DIR, model_dir: Path = MODEL_DIR) -> dict:
    """Write the outputs listed in the module docstring. Returns metrics.json's contents."""
    out_dir.mkdir(parents=True, exist_ok=True)
    methods = list(dict.fromkeys(m for m, _ in runs))
    folds = sorted({k for _, k in runs})
    result = {}
    for name in methods:
        (out_dir / name).mkdir(exist_ok=True)
        per_fold = {}
        for k in folds:
            run = runs[name, k]
            fd = run["fd"]
            np.savez_compressed(out_dir / name / f"fold{k}_outputs.npz", img_id=fd.img_id, split=fd.split,
                                label=fd.y, probs=run["probs"].astype(np.float32))
            per_fold[f"fold{k}"] = {"params": run["params"],
                                    **compute_metrics(fd.y[fd.is_test], run["probs"][fd.is_test])}
        oof = oof_predictions(runs, name)
        oof.to_csv(out_dir / name / "oof_predictions.csv", index=False)
        result[name] = {"test": per_fold}
        if len(folds) == N_FOLDS:
            y = oof["diagnostic"].map(CLASSES.index).to_numpy()
            result[name]["overall_oof"] = compute_metrics(y, oof[[f"prob_{c}" for c in CLASSES]].to_numpy())
    comparison.to_csv(out_dir / "comparison.csv", index=False)
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2))

    if 0 in folds:  # what project.ipynb loads
        fd0 = runs[methods[0], 0]["fd"]
        bundle = {
            "classes": CLASSES,
            "pca_max": PCA_MAX,
            "embedding_pca": runs[methods[0], 0]["pca"],  # fit on fold 0's train embeddings
            "meta_preprocessor": fd0.meta_pre,            # fit on fold 0's train rows
            "methods": {name: {"model": runs[name, 0]["model"], "features": runs[name, 0]["kind"],
                               "params": runs[name, 0]["params"]} for name in methods},
        }
        model_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, model_dir / FINAL_MODEL_PATH.name)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--folds", type=int, nargs="+", default=list(range(N_FOLDS)))
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    comparison, runs = run_cv(args.folds)
    result = export(comparison, runs, args.out)
    if "overall_oof" in next(iter(result.values())):
        table = summarize(comparison, {m: r["overall_oof"] for m, r in result.items()})
        print("\nPooled out-of-fold test metrics (fold_bal_acc = mean / std over the 5 test folds):")
        print(table.round(3).to_string())
        ci = bootstrap(load_oof_table(args.out))
        ci.to_csv(args.out / "bootstrap.csv", index=False)
        gains = ci[(ci["metric"] == "balanced_acc") & (ci["vs"] == "metadata_only")]
        print("\nBalanced accuracy gain over metadata only (the better single model), "
              "95% patient-bootstrap CI:")
        for _, r in gains.iterrows():
            print(f"  {r['method']:<19} {r['estimate']:+.3f}  [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]  "
                  f"p = {r['p']:.4f}")
    print(f"\nSaved to {args.out} and {FINAL_MODEL_PATH}")


if __name__ == "__main__":
    main()
