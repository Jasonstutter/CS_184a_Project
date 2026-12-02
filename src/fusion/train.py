# Fuse the CNN (images) and the metadata model: python -m fusion.train
# Needs results/cnn/ and results/metadata/. Takes about 4 minutes on a laptop CPU.
#
# For each fold, every fusion method is fit on the val rows only, because the CNN is overconfident
# on its own train rows. Hyperparameters are picked by cross-validation inside val, and the test
# fold is only used for the final score.

import json
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from cnn_model.data import CLASSES, N_FOLDS, ROOT, SEED
from cnn_model.train import compute_metrics, flatten_metrics
from fusion.evaluate import bootstrap
from fusion.models import METHODS, average, make_features, make_logreg, predict
from metadata_model.data import FEATURES, get_fold_data, make_preprocessor

OUT_DIR = ROOT / "results" / "fusion"
FINAL_MODEL_PATH = ROOT / "models" / "fusion_fold0.joblib"

PCA_COMPONENTS = 128  # the CNN's 2048-d embedding is reduced to this many components
INNER_SPLITS = 5      # cross-validation folds inside val
INNER_REPEATS = 3     # repeated with different shuffles, since val only has ~370 rows

C_GRID = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]  # smaller C = stronger regularization
D_GRID = [8, 16, 32, 64, 128]                       # number of PCA components to use
# CNN weights for late_average, ordered from 0.5 outwards so ties go to the plain average
W_GRID = sorted(np.round(np.linspace(0, 1, 21), 2).tolist(), key=lambda w: abs(w - 0.5))


def load_fold(k):
    '''Both stages' outputs for fold k, one row per image, in the CNN's row order.'''
    cnn = np.load(ROOT / "results" / "cnn" / f"fold{k}_outputs.npz", allow_pickle=True)
    meta = np.load(ROOT / "results" / "metadata" / f"fold{k}_outputs.npz", allow_pickle=True)
    img_id = cnn["img_id"].astype(str)

    # Put the metadata model's probabilities in the same row order as the CNN's
    meta_probs = pd.DataFrame(meta["probs"], index=meta["img_id"].astype(str)).loc[img_id].to_numpy()

    # Encode the metadata features, with the preprocessor fit on the train rows (like the metadata model)
    train, val, test = get_fold_data(k)
    rows = pd.concat([train.assign(split="train"), val.assign(split="val"), test.assign(split="test")])
    rows = rows.set_index("img_id").loc[img_id]
    assert (rows["split"].to_numpy() == cnn["split"].astype(str)).all(), "CNN and metadata splits differ"
    pre = make_preprocessor().fit(train[FEATURES])

    return {
        "img_id": img_id,
        "patient_id": rows["patient_id"].to_numpy(),
        "split": rows["split"].to_numpy(),
        "y": cnn["label"].astype(int),
        "cnn_probs": cnn["probs"].astype(np.float64),
        "meta_probs": meta_probs.astype(np.float64),
        "embeddings": cnn["embeddings"].astype(np.float32),
        "meta_X": pre.transform(rows[FEATURES]),
        "meta_pre": pre,
    }


def inner_cv_score(X, y, groups, C):
    '''Balanced accuracy of a logistic regression, from cross-validation by patient inside val.'''
    scores = []
    for repeat in range(INNER_REPEATS):
        probs = np.zeros((len(y), len(CLASSES)))
        cv = StratifiedGroupKFold(INNER_SPLITS, shuffle=True, random_state=SEED + repeat)
        for fit_idx, pred_idx in cv.split(X, y, groups):
            model = make_logreg(C).fit(X[fit_idx], y[fit_idx])
            probs[pred_idx] = model.predict_proba(X[pred_idx])
        scores.append(balanced_accuracy_score(y, probs.argmax(axis=1)))
    return np.mean(scores)


def fit_method(method, inputs, is_val, y_val, groups):
    '''Choose a method's hyperparameters on the val rows and fit it.

    Returns (params, model, val score). model is None for the averaging methods (nothing to fit).
    '''
    cnn_val, meta_val = inputs["cnn_probs"][is_val], inputs["meta_probs"][is_val]

    fixed_w = {"cnn_only": 1.0, "metadata_only": 0.0, "late_average_equal": 0.5}
    if method in fixed_w:
        params = {"w": fixed_w[method], "rule": "arithmetic"}
        score = balanced_accuracy_score(y_val, average(cnn_val, meta_val, params["w"]).argmax(axis=1))
        return params, None, score

    if method == "late_average":
        best_score, best_params = -1, None
        for rule in ["arithmetic", "geometric"]:
            for w in W_GRID:
                score = balanced_accuracy_score(y_val, average(cnn_val, meta_val, w, rule).argmax(axis=1))
                if score > best_score:
                    best_score, best_params = score, {"w": w, "rule": rule}
        return best_params, None, best_score

    # The logistic regression methods: choose C (and d, the number of PCA components)
    d_grid = D_GRID if method in ["intermediate", "embedding_only"] else [None]
    best_score, best_params = -1, None
    for C in C_GRID:
        for d in d_grid:
            X = make_features(method, inputs, d)[is_val]
            score = inner_cv_score(X, y_val, groups, C)
            if score > best_score:
                best_score, best_params = score, {"C": C} if d is None else {"C": C, "d": d}

    X = make_features(method, inputs, best_params.get("d"))[is_val]
    model = make_logreg(best_params["C"]).fit(X, y_val)
    return best_params, model, best_score


def run_cv():
    '''Fit every method on every fold and score it on the test fold.

    Returns a comparison table (one row per method and fold) and the out-of-fold predictions (each
    image's predicted class from every method). Saves the predictions to results/fusion/ and fold 0's
    models to FINAL_MODEL_PATH.
    '''
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    warnings.filterwarnings("ignore", message="The least populated class")  # MEL is rare in val
    rows, all_oof = [], []
    for k in range(N_FOLDS):
        fold = load_fold(k)
        is_train, is_val, is_test = (fold["split"] == s for s in ["train", "val", "test"])
        print(f"=== Fold {k}: fit on val {is_val.sum()}, score on test {is_test.sum()} ===")

        # PCA of the CNN embeddings, fit on the train rows (it doesn't use labels, and train has more rows)
        pca = make_pipeline(StandardScaler(), PCA(PCA_COMPONENTS, random_state=SEED))
        pca.fit(fold["embeddings"][is_train])
        inputs = {"cnn_probs": fold["cnn_probs"], "meta_probs": fold["meta_probs"],
                  "pca_scores": pca.transform(fold["embeddings"]), "meta_X": fold["meta_X"]}

        oof = pd.DataFrame({"img_id": fold["img_id"][is_test], "patient_id": fold["patient_id"][is_test],
                            "diagnostic": [CLASSES[i] for i in fold["y"][is_test]], "fold": k})
        fold0_models = {}
        for method in METHODS:
            params, model, val_score = fit_method(method, inputs, is_val, fold["y"][is_val],
                                                  fold["patient_id"][is_val])
            probs = predict(method, params, model, inputs)
            test_metrics = compute_metrics(fold["y"][is_test], probs[is_test])
            rows.append({"method": method, "fold": k, "params": json.dumps(params),
                         "val_cv_balanced_acc": val_score, **flatten_metrics("test", test_metrics)})
            oof[method] = [CLASSES[i] for i in probs[is_test].argmax(axis=1)]
            fold0_models[method] = {"params": params, "model": model}
            print(f"  {method:<19} val bal acc {val_score:.3f}  test bal acc {test_metrics['balanced_acc']:.3f}  "
                  f"SCC recall {test_metrics['recall']['SCC']:.2f}  {params}")
        all_oof.append(oof)

        # Save fold 0's fitted models for project.ipynb
        if k == 0:
            FINAL_MODEL_PATH.parent.mkdir(exist_ok=True)
            joblib.dump({"pca": pca, "meta_preprocessor": fold["meta_pre"], "methods": fold0_models},
                        FINAL_MODEL_PATH)

    comparison = pd.DataFrame(rows)
    oof = pd.concat(all_oof, ignore_index=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    oof.to_csv(OUT_DIR / "oof_predictions.csv", index=False)
    return comparison, oof


def summarize(oof):
    '''Pooled out-of-fold test metrics for each method, plus the mean / std over the 5 test folds.'''
    y = oof["diagnostic"].map(CLASSES.index).to_numpy()
    rows = []
    for method in METHODS:
        # compute_metrics only looks at the predicted class, so one-hot "probabilities" are enough
        pred = oof[method].map(CLASSES.index).to_numpy()
        m = compute_metrics(y, np.eye(len(CLASSES))[pred])
        fold_scores = [balanced_accuracy_score(fold["diagnostic"], fold[method]) for _, fold in oof.groupby("fold")]
        rows.append({"method": method, "balanced_acc": m["balanced_acc"], "macro_f1": m["macro_f1"],
                     "cancer_sens": m["cancer_sensitivity"], "cancer_spec": m["cancer_specificity"],
                     **{f"recall_{c}": m["recall"][c] for c in CLASSES},
                     "fold_bal_acc_mean": np.mean(fold_scores), "fold_bal_acc_std": np.std(fold_scores, ddof=1)})
    return pd.DataFrame(rows).set_index("method")


def main():
    _, oof = run_cv()
    print("\nPooled out-of-fold test metrics:")
    print(summarize(oof).round(3).to_string())

    ci = bootstrap(oof)
    print("\nBalanced accuracy gain over metadata only (the better single model), 95% bootstrap CI:")
    gains = ci[(ci["metric"] == "balanced_acc") & (ci["vs"] == "metadata_only")]
    for _, r in gains.iterrows():
        print(f"  {r['method']:<19} {r['estimate']:+.3f}  [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]  p = {r['p']:.4f}")


if __name__ == "__main__":
    main()
