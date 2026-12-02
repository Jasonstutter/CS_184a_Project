# Compare Logistic Regression, SVM and Random Forest on the metadata: python -m metadata_model.train
# Takes about 3 minutes on a laptop CPU. Saves the chosen model's outputs to results/metadata/.

import json
import warnings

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
from cnn_model.train import compute_metrics, flatten_metrics
from metadata_model.data import FEATURES, get_fold_data, make_preprocessor

OUT_DIR = ROOT / "results" / "metadata"

# The SVM had the best mean validation balanced accuracy (see notebooks/metadata.ipynb).
# Fusion and project.ipynb load its fold 0 model from FINAL_MODEL_PATH.
FINAL_MODEL = "svm"
FINAL_MODEL_PATH = ROOT / "models" / f"metadata_{FINAL_MODEL}_fold0.joblib"

# Each model and the hyperparameters we try for it
MODELS = {
    "logreg": (
        LogisticRegression(max_iter=5000),
        {"C": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]},
    ),
    "svm": (
        # An SVM doesn't output probabilities, so CalibratedClassifierCV turns its scores into
        # probabilities (fusion needs them)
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


def tune(name, train, val):
    '''Try every setting in the model's grid (fit on train, score on val) and return the best one.'''
    estimator, grid = MODELS[name]
    # The classes are very imbalanced, so weight the samples so every class counts equally
    weights = compute_sample_weight("balanced", train["label"])

    best_score, best_params, best_pipe = -1, None, None
    for params in ParameterGrid(grid):
        pipe = Pipeline([("pre", make_preprocessor()), ("clf", clone(estimator).set_params(**params))])
        pipe.fit(train[FEATURES], train["label"], clf__sample_weight=weights)
        score = balanced_accuracy_score(val["label"], pipe.predict_proba(val[FEATURES]).argmax(axis=1))
        if score > best_score:
            best_score, best_params, best_pipe = score, params, pipe
    return best_params, best_pipe


def run_cv():
    '''Tune every model on every fold.

    Returns a comparison table (one row per model and fold) and runs[name][k], which holds
    fold k's fitted pipeline, its rows and the model's probabilities for those rows.
    '''
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    rows = []
    runs = {name: [] for name in MODELS}
    for k in range(N_FOLDS):
        train, val, test = get_fold_data(k)
        print(f"=== Fold {k}: train {len(train)}  val {len(val)}  test {len(test)} ===")
        all_rows = pd.concat([train.assign(split="train"), val.assign(split="val"), test.assign(split="test")],
                             ignore_index=True)
        y = all_rows["label"].to_numpy()
        is_val = (all_rows["split"] == "val").to_numpy()
        is_test = (all_rows["split"] == "test").to_numpy()

        for name in MODELS:
            params, pipe = tune(name, train, val)
            probs = pipe.predict_proba(all_rows[FEATURES])
            val_metrics = compute_metrics(y[is_val], probs[is_val])
            test_metrics = compute_metrics(y[is_test], probs[is_test])
            rows.append({"model": name, "fold": k, "params": json.dumps(params),
                         **flatten_metrics("val", val_metrics), **flatten_metrics("test", test_metrics)})
            runs[name].append({"pipe": pipe, "rows": all_rows, "probs": probs})
            print(f"  {name:<14} val bal acc {val_metrics['balanced_acc']:.3f}  "
                  f"test bal acc {test_metrics['balanced_acc']:.3f}  {params}")
    return pd.DataFrame(rows), runs


def summarize(comparison):
    '''Mean and std over the folds, one row per model.'''
    cols = ["val_balanced_acc", "val_macro_f1", "test_balanced_acc", "test_macro_f1"]
    return comparison.groupby("model")[cols].agg(["mean", "std"]).reindex(list(MODELS))


def oof_predictions(runs, name):
    '''Each image's prediction from the fold model that had it in its test set.'''
    parts = []
    for run in runs[name]:
        rows = run["rows"]
        is_test = (rows["split"] == "test").to_numpy()
        oof = rows.loc[is_test, ["img_id", "patient_id", "diagnostic", "fold"]].copy()
        oof[[f"prob_{c}" for c in CLASSES]] = run["probs"][is_test]
        oof["pred"] = [CLASSES[i] for i in run["probs"][is_test].argmax(axis=1)]
        parts.append(oof)
    return pd.concat(parts, ignore_index=True)


def feature_importance(runs, name):
    '''How much val balanced accuracy drops when each feature is shuffled, per fold.'''
    rows = []
    for k, run in enumerate(runs[name]):
        val = run["rows"][run["rows"]["split"] == "val"]
        result = permutation_importance(run["pipe"], val[FEATURES], val["label"], scoring="balanced_accuracy",
                                        n_repeats=10, random_state=SEED, n_jobs=-1)
        for i, feature in enumerate(FEATURES):
            rows.append({"fold": k, "feature": feature, "importance": result.importances_mean[i],
                         "std": result.importances_std[i]})
    return pd.DataFrame(rows)


def export(runs, name):
    '''Save the chosen model's outputs to results/metadata/ and its fold 0 model to models/.'''
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for k, run in enumerate(runs[name]):
        rows = run["rows"]
        # Probabilities for every image from fold k's model, in the same format as the CNN's (input to fusion)
        np.savez_compressed(OUT_DIR / f"fold{k}_outputs.npz", img_id=rows["img_id"].to_numpy(),
                            split=rows["split"].to_numpy(), label=rows["label"].to_numpy(),
                            probs=run["probs"].astype(np.float32))
    oof_predictions(runs, name).to_csv(OUT_DIR / "oof_predictions.csv", index=False)

    model_path = ROOT / "models" / f"metadata_{name}_fold0.joblib"
    model_path.parent.mkdir(exist_ok=True)
    joblib.dump(runs[name][0]["pipe"], model_path)


def main():
    comparison, runs = run_cv()
    print("\nMean and std over the folds (the model is chosen on val balanced accuracy):")
    print(summarize(comparison).round(3).to_string())

    best = comparison.groupby("model")["val_balanced_acc"].mean().idxmax()
    print(f"\nBest on validation: {best}   saving FINAL_MODEL: {FINAL_MODEL}")
    if best != FINAL_MODEL:
        print(f"WARNING: {best} beat {FINAL_MODEL} on validation this run")

    export(runs, FINAL_MODEL)
    oof = oof_predictions(runs, FINAL_MODEL)
    m = compute_metrics(oof["diagnostic"].map(CLASSES.index).to_numpy(), oof[[f"prob_{c}" for c in CLASSES]].to_numpy())
    print(f"\n{FINAL_MODEL}, all folds pooled: bal acc {m['balanced_acc']:.3f}  macro f1 {m['macro_f1']:.3f}  "
          f"cancer sens {m['cancer_sensitivity']:.3f}  spec {m['cancer_specificity']:.3f}")


if __name__ == "__main__":
    main()
