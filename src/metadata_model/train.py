"""Metadata-only stage: compare Logistic Regression, SVM and Random Forest, keep the best.

The walkthrough is notebooks/metadata_2_models.ipynb. To rerun everything in one go:

    python -m metadata_model.train            # all 5 folds, about 2 min on a laptop CPU
    python -m metadata_model.train --folds 0  # quick check on one fold

Protocol, per outer test fold k (the same train/val/test split the CNN used):
  1. For each model family, try every hyperparameter setting in its grid: fit on train,
     score balanced accuracy on val. Keep the best setting (the model fit on train only, so
     its val predictions stay unbiased for fusion).
  2. Score that model on the test fold (reported only, never used to choose anything).
Then the family with the highest mean VALIDATION balanced accuracy over the folds is the
metadata model. Test scores are never used for any choice.

export() writes (results/metadata/, gitignored), in the same shape as the CNN's outputs:
  fold{k}_outputs.npz      img_id, split (train/val/test), label, probs [N,6] for EVERY
                           image, from the chosen family's fold-k model -> input to fusion
  oof_predictions.csv      each image's test-fold prediction (prob_ACK ... prob_SEK, pred)
  fold{k}_model.joblib     the chosen family's fitted pipeline for fold k
  model_comparison.csv     every family x fold: best params, val and test metrics
  feature_importance.csv   chosen family's permutation importance on val rows, per fold
  metrics.json             chosen family, per-fold and pooled out-of-fold test metrics
plus models/metadata_svm_fold0.joblib (FINAL_MODEL_PATH), the fold-0 model that project.ipynb
and fusion load.
"""

import argparse
import json
import shutil
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight

from cnn_model.data import CLASSES, N_FOLDS, ROOT, SEED
from cnn_model.train import compute_metrics
from metadata_model.data import FEATURES, get_fold_data, load_metadata, make_preprocessor

OUT_DIR = ROOT / "results" / "metadata"
MODEL_DIR = ROOT / "models"

# The metadata model we use, chosen in notebooks/metadata_2_models.ipynb (best mean validation
# balanced accuracy over the 5 folds). Fusion and project.ipynb load FINAL_MODEL_PATH.
FINAL_MODEL = "svm"
FINAL_MODEL_PATH = MODEL_DIR / f"metadata_{FINAL_MODEL}_fold0.joblib"

# The classes are very imbalanced, so every family is fit with balanced sample weights
# (each class counts equally; the same as class_weight="balanced").
MODELS = {
    "logreg": (
        LogisticRegression(max_iter=5000),
        {"C": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]},
    ),
    "svm": (
        # SVMs output scores, not probabilities; sigmoid (Platt) calibration fit with internal
        # 5-fold CV on the training rows turns them into class probabilities for fusion.
        CalibratedClassifierCV(SVC(random_state=SEED), ensemble=False),
        [
            {"estimator__kernel": ["linear"], "estimator__C": [0.01, 0.1, 1.0]},
            {"estimator__kernel": ["rbf"], "estimator__C": [0.3, 1.0, 3.0, 10.0, 30.0],
             "estimator__gamma": ["scale", 0.01, 0.03, 0.1]},
        ],
    ),
    "random_forest": (
        RandomForestClassifier(n_estimators=500, n_jobs=-1, random_state=SEED),
        {"max_depth": [None, 8, 16], "min_samples_leaf": [1, 3, 10], "max_features": ["sqrt", 0.5]},
    ),
}


def make_pipeline(name: str, params: dict) -> Pipeline:
    estimator, _ = MODELS[name]
    return Pipeline([("pre", make_preprocessor()), ("clf", clone(estimator).set_params(**params))])


def tune(name: str, train: pd.DataFrame, val: pd.DataFrame):
    """Grid search with a fixed train/val split. Returns (params, val score, fitted pipeline)."""
    weights = compute_sample_weight("balanced", train["label"])
    best = (None, -np.inf, None)
    for params in ParameterGrid(MODELS[name][1]):
        pipe = make_pipeline(name, params)
        pipe.fit(train[FEATURES], train["label"], clf__sample_weight=weights)
        score = balanced_accuracy_score(val["label"], pipe.predict_proba(val[FEATURES]).argmax(1))
        if score > best[1]:
            best = (params, score, pipe)
    return best


def flat(prefix: str, metrics: dict) -> dict:
    """compute_metrics output -> one flat row, e.g. val_balanced_acc, test_recall_SCC."""
    row = {f"{prefix}_{k}": v for k, v in metrics.items() if k != "recall"}
    row.update({f"{prefix}_recall_{c}": r for c, r in metrics["recall"].items()})
    return row


def run_cv(folds=range(N_FOLDS), verbose=True):
    """Tune every family on every fold.

    Returns (comparison, runs): comparison has one row per family x fold (best params, val
    and test metrics); runs[(family, k)] holds the fitted pipeline, the fold's rows (with a
    `split` column) and the model's probabilities for every one of those rows.
    """
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    meta = load_metadata()
    rows, runs = [], {}
    for k in folds:
        train, val, test = get_fold_data(k, meta)
        if verbose:
            print(f"=== Fold {k}: train {len(train)}  val {len(val)}  test {len(test)} ===")
        rows_k = pd.concat([train.assign(split="train"), val.assign(split="val"),
                            test.assign(split="test")], ignore_index=True)
        y = rows_k["label"].to_numpy()
        for name in MODELS:
            t0 = time.time()
            params, _, pipe = tune(name, train, val)
            probs = pipe.predict_proba(rows_k[FEATURES])
            metrics = {s: compute_metrics(y[rows_k["split"] == s], probs[rows_k["split"] == s])
                       for s in ("val", "test")}
            rows.append({"model": name, "fold": k, "params": json.dumps(params),
                         **flat("val", metrics["val"]), **flat("test", metrics["test"])})
            runs[name, k] = {"pipe": pipe, "rows": rows_k, "probs": probs}
            if verbose:
                print(f"  {name:<14} val bal acc {metrics['val']['balanced_acc']:.3f}  "
                      f"test bal acc {metrics['test']['balanced_acc']:.3f}  "
                      f"({time.time() - t0:.0f} s)  {params}")
    return pd.DataFrame(rows), runs


def summarize(comparison: pd.DataFrame) -> pd.DataFrame:
    """Mean and std over folds of the headline val / test metrics, one row per family."""
    cols = ["val_balanced_acc", "val_macro_f1", "test_balanced_acc", "test_macro_f1"]
    return comparison.groupby("model")[cols].agg(["mean", "std"]).reindex(list(MODELS))


def choose(comparison: pd.DataFrame) -> str:
    """The family with the best mean validation balanced accuracy (test is never used)."""
    return comparison.groupby("model")["val_balanced_acc"].mean().idxmax()


def oof_predictions(runs: dict, name: str) -> pd.DataFrame:
    """Each image's prediction from the fold model that held it out as test."""
    parts = []
    for (family, k), run in sorted(runs.items(), key=lambda kv: kv[0][1]):
        if family != name:
            continue
        is_test = (run["rows"]["split"] == "test").to_numpy()
        oof = run["rows"].loc[is_test, ["img_id", "patient_id", "diagnostic", "fold"]].copy()
        oof[[f"prob_{c}" for c in CLASSES]] = run["probs"][is_test]
        oof["pred"] = [CLASSES[i] for i in run["probs"][is_test].argmax(1)]
        parts.append(oof)
    return pd.concat(parts, ignore_index=True)


def feature_importance(runs: dict, name: str, n_repeats: int = 10) -> pd.DataFrame:
    """Permutation importance (drop in val balanced accuracy when a feature is shuffled),
    per fold. Uses val rows, so any feature selection for fusion never sees the test fold."""
    rows = []
    for (family, k), run in sorted(runs.items(), key=lambda kv: kv[0][1]):
        if family != name:
            continue
        val = run["rows"][run["rows"]["split"] == "val"]
        imp = permutation_importance(run["pipe"], val[FEATURES], val["label"], scoring="balanced_accuracy",
                                     n_repeats=n_repeats, random_state=SEED, n_jobs=-1)
        rows += [{"fold": k, "feature": f, "importance": m, "std": s}
                 for f, m, s in zip(FEATURES, imp.importances_mean, imp.importances_std)]
    return pd.DataFrame(rows)


def export(comparison: pd.DataFrame, runs: dict, name: str, out_dir: Path = OUT_DIR,
           model_dir: Path = MODEL_DIR) -> dict:
    """Write the chosen family's outputs (see the module docstring). Returns metrics.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    folds = sorted(k for family, k in runs if family == name)
    per_fold = {}
    for k in folds:
        run = runs[name, k]
        np.savez_compressed(out_dir / f"fold{k}_outputs.npz", img_id=run["rows"]["img_id"].to_numpy(),
                            split=run["rows"]["split"].to_numpy(), label=run["rows"]["label"].to_numpy(),
                            probs=run["probs"].astype(np.float32))
        joblib.dump(run["pipe"], out_dir / f"fold{k}_model.joblib")
        is_test = (run["rows"]["split"] == "test").to_numpy()
        per_fold[f"fold{k}"] = compute_metrics(run["rows"]["label"].to_numpy()[is_test], run["probs"][is_test])

    oof = oof_predictions(runs, name)
    oof.to_csv(out_dir / "oof_predictions.csv", index=False)
    comparison.to_csv(out_dir / "model_comparison.csv", index=False)
    feature_importance(runs, name).to_csv(out_dir / "feature_importance.csv", index=False)

    result = {"chosen_model": name, "features": FEATURES, "test": per_fold}
    if len(folds) == N_FOLDS:  # pooled out-of-fold metrics
        y = oof["diagnostic"].map(CLASSES.index).to_numpy()
        result["overall_oof"] = compute_metrics(y, oof[[f"prob_{c}" for c in CLASSES]].to_numpy())
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2))

    if 0 in folds:  # the model project.ipynb loads
        model_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy(out_dir / "fold0_model.joblib", model_dir / f"metadata_{name}_fold0.joblib")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--folds", type=int, nargs="+", default=list(range(N_FOLDS)))
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    comparison, runs = run_cv(args.folds)
    print("\nMean (std) over folds; the model is chosen on val balanced accuracy:")
    print(summarize(comparison).round(3).to_string())
    best = choose(comparison)
    print(f"\nBest on validation: {best}   exporting FINAL_MODEL: {FINAL_MODEL}")
    if best != FINAL_MODEL:
        print(f"WARNING: {best} beat FINAL_MODEL on validation this run; update FINAL_MODEL if intended.")
    result = export(comparison, runs, FINAL_MODEL, args.out)
    print(json.dumps(result.get("overall_oof", result["test"]), indent=2))
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
