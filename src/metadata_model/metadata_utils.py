
"""
metadata_utils.py

Shared metadata preprocessing, grouped cross-validation,
hyperparameter tuning, evaluation, and visualization.

Uses existing patient-grouped folds:
data/splits/folds.csv
"""

from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    confusion_matrix
)
from sklearn.inspection import permutation_importance

from scipy import sparse

# 1. PROJECT PATHS AND SETTINGS

ROOT = Path(__file__).resolve().parents[2]

METADATA_CSV = ROOT / "data" / "raw" / "metadata.csv"
FOLDS_CSV = ROOT / "data" / "splits" / "folds.csv"

OUTPUT_DIR = ROOT / "results" / "metadata"

N_FOLDS = 5
INNER_FOLDS = 4
SEED = 184

CLASSES = ["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"]

sns.set_theme(style="whitegrid")


# 2. EIGHT DIFFERENT FEATURE COMBINATIONS

FEATURE_SETS = {

    # Experiment 1
    "01_Age": [
        "age"
    ],

    # Experiment 2
    "02_Smoking_Drinking": [
        "smoke",
        "drink"
    ],

    # Experiment 3
    "03_Demographics": [
        "age",
        "gender",
        "fitspatrick"
    ],

    # Experiment 4
    "04_Medical_History": [
        "skin_cancer_history",
        "cancer_history"
    ],

    # Experiment 5
    "05_Lifestyle": [
        "smoke",
        "drink",
        "pesticide",
        "has_piped_water",
        "has_sewage_system"
    ],

    # Experiment 6
    "06_Lesion_Characteristics": [
        "region",
        "diameter_1",
        "diameter_2",
        "fitspatrick"
    ],

    # Experiment 7
    "07_Symptoms": [
        "itch",
        "grew",
        "hurt",
        "changed",
        "bleed",
        "elevation"
    ],

    # Experiment 8
    "08_All_Metadata": [
        "age",
        "gender",
        "fitspatrick",
        "background_father",
        "background_mother",
        "smoke",
        "drink",
        "pesticide",
        "has_piped_water",
        "has_sewage_system",
        "skin_cancer_history",
        "cancer_history",
        "region",
        "diameter_1",
        "diameter_2",
        "itch",
        "grew",
        "hurt",
        "changed",
        "bleed",
        "elevation"
    ]
}


# Only these feature sets receive decision-boundary graphs.
DECISION_BOUNDARY_FEATURE_SETS = [
    "02_Smoking_Drinking",
    "03_Demographics",
    "04_Medical_History",
    "05_Lifestyle",
    "06_Lesion_Characteristics",
    "07_Symptoms"
]


# Numerical metadata columns
NUMERICAL_FEATURES = [
    "age",
    "fitspatrick",
    "diameter_1",
    "diameter_2"
]

# 3. LOAD METADATA AND EXISTING FOLDS

def load_data():

    print("\nLoading metadata.csv...")

    if not METADATA_CSV.exists():
        raise FileNotFoundError(
            f"Metadata file not found: {METADATA_CSV}"
        )

    if not FOLDS_CSV.exists():
        raise FileNotFoundError(
            f"Fold file not found: {FOLDS_CSV}"
        )

    metadata = pd.read_csv(METADATA_CSV)
    folds = pd.read_csv(FOLDS_CSV)

    required_metadata = [
        "img_id",
        "patient_id",
        "diagnostic"
    ]

    required_folds = [
        "img_id",
        "patient_id",
        "diagnostic",
        "fold"
    ]

    for col in required_metadata:
        if col not in metadata.columns:
            raise ValueError(
                f"Missing metadata column: {col}"
            )

    for col in required_folds:
        if col not in folds.columns:
            raise ValueError(
                f"Missing folds column: {col}"
            )

    if metadata["img_id"].duplicated().any():
        raise ValueError("Duplicate img_id values in metadata.csv.")

    if folds["img_id"].duplicated().any():
        raise ValueError("Duplicate img_id values in folds.csv.")

    print("Loading existing patient-grouped folds...")

    df = metadata.merge(
        folds[["img_id", "patient_id", "diagnostic", "fold"]],
        on="img_id",
        how="inner",
        suffixes=("_metadata", "_fold"),
        validate="one_to_one"
    )

    if len(df) != len(metadata):
        raise ValueError(
            "Some metadata rows were not matched to folds.csv."
        )

    # Verify patient and diagnosis consistency.
    for col in ["patient_id", "diagnostic"]:

        metadata_values = df[f"{col}_metadata"].astype(str)
        fold_values = df[f"{col}_fold"].astype(str)

        if not metadata_values.equals(fold_values):
            raise ValueError(
                f"{col} does not match between metadata.csv and folds.csv."
            )

    df["patient_id"] = df["patient_id_fold"]
    df["diagnostic"] = df["diagnostic_fold"]

    df = df.drop(
        columns=[
            "patient_id_metadata",
            "patient_id_fold",
            "diagnostic_metadata",
            "diagnostic_fold"
        ]
    )

    if not set(df["diagnostic"].unique()).issubset(CLASSES):
        raise ValueError("Unexpected diagnostic labels found.")

    if set(df["diagnostic"].unique()) != set(CLASSES):
        raise ValueError("One or more expected diagnostic classes are missing.")

    if df["fold"].isna().any():
        raise ValueError("Missing fold assignments.")

    df["fold"] = pd.to_numeric(df["fold"], errors="raise").astype(int)

    if set(df["fold"].unique()) != set(range(N_FOLDS)):
        raise ValueError("Expected folds numbered 0 through 4.")

    # Verify patients are not spread across multiple folds.
    if (df.groupby("patient_id")["fold"].nunique() > 1).any():
        raise ValueError("Patient leakage detected across folds.")

    # Normalize unknown values.
    df = df.replace(
        ["UNK", "UNKNOWN", "unknown", "unk", ""],
        np.nan
    )

    # Normalize Boolean metadata.
    boolean_features = [
        "smoke",
        "drink",
        "pesticide",
        "skin_cancer_history",
        "cancer_history",
        "has_piped_water",
        "has_sewage_system",
        "itch",
        "grew",
        "hurt",
        "changed",
        "bleed",
        "elevation"
    ]

    for col in boolean_features:

        if col in df.columns:

            df[col] = df[col].replace({
                True: "TRUE",
                False: "FALSE",
                "True": "TRUE",
                "False": "FALSE",
                "true": "TRUE",
                "false": "FALSE"
            })

    # Convert numerical columns.
    for col in NUMERICAL_FEATURES:

        if col in df.columns:

            df[col] = pd.to_numeric(
                df[col],
                errors="coerce"
            )

    print("\nMetadata loaded successfully.")

    print("Total samples:", len(df))
    print("Patients:", df["patient_id"].nunique())

    print("\nDiagnosis distribution:")
    print(df["diagnostic"].value_counts())

    print("\nExisting fold distribution:")
    print(
        pd.crosstab(
            df["fold"],
            df["diagnostic"]
        )
    )

    return df


# 4. PREPROCESSING PIPELINE

def create_preprocessor(features, scale=True):

    numeric_cols = [
        col for col in features
        if col in NUMERICAL_FEATURES
    ]

    categorical_cols = [
        col for col in features
        if col not in numeric_cols
    ]

    transformers = []

    if numeric_cols:

        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            (
                "scaler",
                StandardScaler() if scale else "passthrough"
            )
        ])

        transformers.append(
            ("numeric", numeric_pipeline, numeric_cols)
        )

    if categorical_cols:

        categorical_pipeline = Pipeline([
            (
                "imputer",
                SimpleImputer(strategy="most_frequent")
            ),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore")
            )
        ])

        transformers.append(
            ("categorical", categorical_pipeline, categorical_cols)
        )

    return ColumnTransformer(transformers)


# 5. OUTPUT DIRECTORIES

def get_output_directory(model_name):

    name = model_name.lower().replace(" ", "_")

    output = OUTPUT_DIR / name

    (output / "graphs").mkdir(
        parents=True,
        exist_ok=True
    )

    (output / "graphs" / "decision_boundaries").mkdir(
        parents=True,
        exist_ok=True
    )

    return output

# 6. STANDARD PERFORMANCE GRAPHS

def generate_graphs(
    results_df,
    predictions_df,
    importance_df,
    output_dir,
    model_name
):

    graph_dir = output_dir / "graphs"
    graph_dir.mkdir(parents=True, exist_ok=True)

    # Graph 1: Balanced Accuracy

    plt.figure(figsize=(13, 6))

    sns.barplot(
        data=results_df,
        x="Feature Set",
        y="Balanced Accuracy Mean",
        color="steelblue"
    )

    plt.errorbar(
        x=np.arange(len(results_df)),
        y=results_df["Balanced Accuracy Mean"],
        yerr=results_df["Balanced Accuracy Std"],
        fmt="none",
        color="black",
        capsize=4
    )

    plt.xticks(rotation=35, ha="right")
    plt.ylim(0, 1)

    plt.title(
        f"{model_name}: Balanced Accuracy Comparison"
    )

    plt.tight_layout()

    plt.savefig(
        graph_dir / "balanced_accuracy.png",
        dpi=300
    )

    plt.close()

    # Graph 2: Macro F1

    plt.figure(figsize=(13, 6))

    sns.barplot(
        data=results_df,
        x="Feature Set",
        y="Macro F1 Mean",
        color="darkorange"
    )

    plt.errorbar(
        x=np.arange(len(results_df)),
        y=results_df["Macro F1 Mean"],
        yerr=results_df["Macro F1 Std"],
        fmt="none",
        color="black",
        capsize=4
    )

    plt.xticks(rotation=35, ha="right")
    plt.ylim(0, 1)

    plt.title(
        f"{model_name}: Macro F1 Comparison"
    )

    plt.tight_layout()

    plt.savefig(
        graph_dir / "macro_f1.png",
        dpi=300
    )

    plt.close()

    # Graph 3: Confusion Matrix

    best_feature = results_df.sort_values(
        "Balanced Accuracy Mean",
        ascending=False
    ).iloc[0]["Feature Set"]

    best_predictions = predictions_df[
        predictions_df["Feature Set"] == best_feature
    ]

    cm = confusion_matrix(
        best_predictions["Actual"],
        best_predictions["Predicted"],
        labels=CLASSES
    )

    plt.figure(figsize=(9, 7))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASSES,
        yticklabels=CLASSES
    )

    plt.xlabel("Predicted Diagnosis")
    plt.ylabel("Actual Diagnosis")

    plt.title(
        f"{model_name}: Confusion Matrix\n{best_feature}"
    )

    plt.tight_layout()

    plt.savefig(
        graph_dir / "confusion_matrix.png",
        dpi=300
    )

    plt.close()

    # Graph 4: Feature Importance

    if not importance_df.empty:

        plot_data = importance_df.sort_values(
            "Importance",
            ascending=False
        ).head(20).sort_values("Importance")

        plt.figure(figsize=(10, 8))

        sns.barplot(
            data=plot_data,
            x="Importance",
            y="Feature",
            color="seagreen"
        )

        plt.title(
            f"{model_name}: Permutation Feature Importance"
        )

        plt.tight_layout()

        plt.savefig(
            graph_dir / "feature_importance.png",
            dpi=300
        )

        plt.close()

    # Graph 5: Per-Class Recall

    recall_rows = []

    for feature in FEATURE_SETS:

        subset = predictions_df[
            predictions_df["Feature Set"] == feature
        ]

        for cls in CLASSES:

            actual = subset["Actual"] == cls
            predicted = subset["Predicted"] == cls

            denominator = actual.sum()

            recall = (
                ((actual & predicted).sum() / denominator)
                if denominator else 0
            )

            recall_rows.append({
                "Feature Set": feature,
                "Class": cls,
                "Recall": recall
            })

    recall_df = pd.DataFrame(recall_rows)

    plt.figure(figsize=(14, 7))

    sns.barplot(
        data=recall_df,
        x="Feature Set",
        y="Recall",
        hue="Class"
    )

    plt.xticks(rotation=35, ha="right")
    plt.ylim(0, 1)

    plt.title(
        f"{model_name}: Per-Class Recall"
    )

    plt.legend(title="Diagnosis")
    plt.tight_layout()

    plt.savefig(
        graph_dir / "per_class_recall.png",
        dpi=300
    )

    plt.close()

    recall_df.to_csv(
        output_dir / "per_class_recall.csv",
        index=False
    )

# 7. DECISION-BOUNDARY VISUALIZATION

def generate_decision_boundary(
    fitted_model,
    X_train,
    X_test,
    y_test,
    feature_name,
    output_dir,
    model_name
):
    """
    Creates a 2D PCA-projected decision-boundary plot.

    The fitted classifier remains the actual model trained
    in the original encoded feature space.

    PCA is used to display its decision regions in 2D.
    The PCA grid is inverse-transformed before classification.
    """

    print(
        f"Generating decision boundary: {feature_name}"
    )

    boundary_dir = (
        output_dir /
        "graphs" /
        "decision_boundaries"
    )

    boundary_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # Access the fitted preprocessing stage.
    preprocessor = fitted_model.named_steps["preprocessing"]

    classifier = fitted_model.named_steps["classifier"]

    # Transform training and test data.
    train_transformed = preprocessor.transform(X_train)
    test_transformed = preprocessor.transform(X_test)

    # PCA requires dense arrays.
    if sparse.issparse(train_transformed):
        train_transformed = train_transformed.toarray()

    if sparse.issparse(test_transformed):
        test_transformed = test_transformed.toarray()

    train_transformed = np.asarray(train_transformed)
    test_transformed = np.asarray(test_transformed)

    # PCA requires at least two encoded dimensions.
    if train_transformed.shape[1] < 2:

        warnings.warn(
            f"{feature_name}: fewer than two encoded dimensions. "
            "Decision-boundary graph skipped."
        )

        return

    if np.isnan(train_transformed).any():
        raise ValueError(
            f"NaN values remain after preprocessing: {feature_name}"
        )

    # Fit PCA only on the outer training fold.
    pca = PCA(
        n_components=2,
        random_state=SEED
    )

    train_2d = pca.fit_transform(train_transformed)
    test_2d = pca.transform(test_transformed)

    # Determine plotting limits.
    x_min = train_2d[:, 0].min() - 1
    x_max = train_2d[:, 0].max() + 1

    y_min = train_2d[:, 1].min() - 1
    y_max = train_2d[:, 1].max() + 1

    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 180),
        np.linspace(y_min, y_max, 180)
    )

    grid_2d = np.c_[
        xx.ravel(),
        yy.ravel()
    ]

    # Map the PCA grid back to the original encoded space.
    grid_original = pca.inverse_transform(grid_2d)

    # Predict using the original fitted classifier.
    grid_predictions = classifier.predict(grid_original)

    label_encoder = LabelEncoder()
    label_encoder.fit(CLASSES)

    grid_numeric = label_encoder.transform(
        grid_predictions
    )

    Z = grid_numeric.reshape(xx.shape)

    # Convert test labels into category numbers.
    y_test_numeric = label_encoder.transform(
        np.asarray(y_test)
    )

    # Plot decision regions.
    plt.figure(figsize=(11, 8))

    colors = [
        "#4C72B0",
        "#DD8452",
        "#55A868",
        "#C44E52",
        "#8172B2",
        "#937860"
    ]

    plt.contourf(
        xx,
        yy,
        Z,
        levels=np.arange(len(CLASSES) + 1) - 0.5,
        colors=colors,
        alpha=0.22
    )

    # Plot held-out test samples.
    for class_index, class_name in enumerate(CLASSES):

        mask = y_test_numeric == class_index

        if mask.any():

            plt.scatter(
                test_2d[mask, 0],
                test_2d[mask, 1],
                color=colors[class_index],
                label=class_name,
                edgecolors="black",
                linewidths=0.35,
                s=35,
                alpha=0.85
            )

    plt.xlabel(
        f"Principal Component 1 "
        f"({pca.explained_variance_ratio_[0] * 100:.1f}% variance)"
    )

    plt.ylabel(
        f"Principal Component 2 "
        f"({pca.explained_variance_ratio_[1] * 100:.1f}% variance)"
    )

    plt.title(
        f"{model_name}\n"
        f"Decision Boundary: {feature_name}\n"
        f"2D PCA Projection"
    )

    plt.legend(
        title="Diagnostic Category",
        loc="best"
    )

    plt.tight_layout()

    filename = (
        feature_name.lower() +
        "_decision_boundary.png"
    )

    plt.savefig(
        boundary_dir / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(
        "Saved:",
        boundary_dir / filename
    )

# 8. RUN MODEL EXPERIMENTS

def run_experiment(
    model_name,
    estimator,
    parameter_grid,
    scale=True
):

    output_dir = get_output_directory(model_name)

    df = load_data()

    results = []
    predictions = []
    importance_rows = []

    y = df["diagnostic"].reset_index(drop=True)

    groups = df["patient_id"].reset_index(drop=True)

    outer_folds = df["fold"].to_numpy()

    excluded_columns = [
        "diagnostic",
        "patient_id",
        "lesion_id",
        "img_id",
        "biopsed",
        "biopsied",
        "fold"
    ]

    X = df.drop(
        columns=excluded_columns,
        errors="ignore"
    ).reset_index(drop=True)

    print("\n" + "=" * 65)
    print(model_name.upper())
    print("=" * 65)

    print("\nRunning all eight feature experiments...")

    # EIGHT FEATURE SETS

    for feature_name, requested_features in FEATURE_SETS.items():

        features = [
            col for col in requested_features
            if col in X.columns
        ]

        missing = [
            col for col in requested_features
            if col not in X.columns
        ]

        if missing:

            warnings.warn(
                f"{feature_name}: missing columns skipped: {missing}"
            )

        if not features:

            raise ValueError(
                f"No usable features found for {feature_name}."
            )

        print("\n" + "=" * 65)
        print("Experiment:", feature_name)
        print("Features:", features)
        print("=" * 65)

        fold_balanced = []
        fold_f1 = []
        
        # FIVE EXISTING OUTER FOLDS

        for fold_number in range(N_FOLDS):

            print(
                f"\nEvaluating fold {fold_number}..."
            )

            test_idx = np.flatnonzero(
                outer_folds == fold_number
            )

            train_idx = np.flatnonzero(
                outer_folds != fold_number
            )

            X_train = X.iloc[train_idx][features]
            X_test = X.iloc[test_idx][features]

            y_train = y.iloc[train_idx]
            y_test = y.iloc[test_idx]

            groups_train = groups.iloc[train_idx]

            # Preprocessing and classifier. Feature combinations are defined in FEATURE_SETS.
            # No SelectPercentile is used, avoiding zero-feature and failures for experiments with only one feature.

            pipeline = Pipeline([
                (
                    "preprocessing",
                    create_preprocessor(
                        features,
                        scale=scale
                    )
                ),
                (
                    "classifier",
                    clone(estimator)
                )
            ])

            # INNER GROUPED CROSS-VALIDATION

            inner_cv = StratifiedGroupKFold(
                n_splits=INNER_FOLDS,
                shuffle=True,
                random_state=SEED + fold_number
            )

            search = GridSearchCV(
                estimator=pipeline,
                param_grid=parameter_grid,
                scoring="balanced_accuracy",
                cv=inner_cv,
                n_jobs=1,
                refit=True,
                error_score="raise"
            )

            search.fit(
                X_train,
                y_train,
                groups=groups_train
            )

            best_model = search.best_estimator_

            # OUTER TEST EVALUATION

            y_pred = best_model.predict(X_test)

            balanced_acc = balanced_accuracy_score(
                y_test,
                y_pred
            )

            macro_f1 = f1_score(
                y_test,
                y_pred,
                labels=CLASSES,
                average="macro",
                zero_division=0
            )

            fold_balanced.append(balanced_acc)
            fold_f1.append(macro_f1)

            print(
                f"Fold {fold_number} | "
                f"Balanced Accuracy: {balanced_acc:.4f} | "
                f"Macro F1: {macro_f1:.4f}"
            )

            print(
                "Best hyperparameters:",
                search.best_params_
            )

            # SAVE OUT-OF-FOLD PREDICTIONS

            for img_id, patient_id, actual, predicted in zip(
                df.iloc[test_idx]["img_id"],
                groups.iloc[test_idx],
                y_test,
                y_pred
            ):

                predictions.append({
                    "Algorithm": model_name,
                    "Feature Set": feature_name,
                    "Fold": fold_number,
                    "img_id": img_id,
                    "patient_id": patient_id,
                    "Actual": actual,
                    "Predicted": predicted
                })

            # SAVE TRAINED MODEL

            model_filename = (
                f"{feature_name}_fold{fold_number}.joblib"
            )

            joblib.dump(
                best_model,
                output_dir / model_filename
            )

            # PERMUTATION FEATURE IMPORTANCE

            importance = permutation_importance(
                best_model,
                X_test,
                y_test,
                scoring="balanced_accuracy",
                n_repeats=5,
                random_state=SEED,
                n_jobs=1
            )

            for feature, value in zip(
                features,
                importance.importances_mean
            ):

                importance_rows.append({
                    "Feature Set": feature_name,
                    "Feature": feature,
                    "Importance": float(value),
                    "Fold": fold_number
                })

            # NEW DECISION-BOUNDARY GRAPHS

            # Generating decision boundaries from feature sets 2-7
            # Use the first outer fold's fitteed model and other 7 sets& 5 folds evaluated normally

            if (
                fold_number == 0
                and feature_name in DECISION_BOUNDARY_FEATURE_SETS
            ):

                generate_decision_boundary(
                    fitted_model=best_model,
                    X_train=X_train,
                    X_test=X_test,
                    y_test=y_test,
                    feature_name=feature_name,
                    output_dir=output_dir,
                    model_name=model_name
                )

        # MEAN AND STANDARD DEVIATION

        results.append({

            "Algorithm": model_name,

            "Feature Set": feature_name,

            "Balanced Accuracy Mean": np.mean(
                fold_balanced
            ),

            "Balanced Accuracy Std": np.std(
                fold_balanced,
                ddof=1
            ),

            "Macro F1 Mean": np.mean(
                fold_f1
            ),

            "Macro F1 Std": np.std(
                fold_f1,
                ddof=1
            )

        })

    # SAVE NUMERICAL RESULTS

    results_df = pd.DataFrame(results)

    predictions_df = pd.DataFrame(predictions)

    importance_df = pd.DataFrame(importance_rows)

    name = model_name.lower().replace(" ", "_")

    results_df.to_csv(
        output_dir / f"{name}_results.csv",
        index=False
    )

    predictions_df.to_csv(
        output_dir / f"{name}_predictions.csv",
        index=False
    )

    importance_df.to_csv(
        output_dir / "permutation_feature_importance.csv",
        index=False
    )

    # IDENTIFY BEST CONFIGURATION

    best_feature = results_df.sort_values(
        "Balanced Accuracy Mean",
        ascending=False
    ).iloc[0]["Feature Set"]

    print("\nBest feature configuration:", best_feature)

    best_importance = (
        importance_df[
            importance_df["Feature Set"] == best_feature
        ]
        .groupby("Feature", as_index=False)["Importance"]
        .mean()
        .sort_values(
            "Importance",
            ascending=False
        )
    )

    best_importance.to_csv(
        output_dir / "best_feature_importance.csv",
        index=False
    )

    # GENERATE EXISTING PERFORMANCE GRAPHS

    print("\nGenerating performance graphs...")

    generate_graphs(
        results_df=results_df,
        predictions_df=predictions_df,
        importance_df=best_importance,
        output_dir=output_dir,
        model_name=model_name
    )
    
    # FINAL RESULTS

    print("\n" + "=" * 65)
    print(model_name.upper(), "FINAL RESULTS")
    print("=" * 65)

    print(
        results_df.sort_values(
            "Balanced Accuracy Mean",
            ascending=False
        ).to_string(index=False)
    )

    print("\nCompleted", model_name, "experiments!")

    print("\nResults, CSV files, models, and graphs saved to:")
    print(output_dir)

    return results_df, predictions_df, best_importance
