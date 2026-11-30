
"""
PAD-UFES-20 Logistic Regression metadata experiments.

Run from project root:
    python src/metadata_model/logistic.py
"""

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV
from sklearn.metrics import log_loss

from metadata_utils import (
    run_experiment,
    load_data,
    FEATURE_SETS,
    N_FOLDS,
    INNER_FOLDS,
    SEED,
    OUTPUT_DIR,
    create_preprocessor
)

# 1. SETTINGS

MODEL_NAME = "logistic_regression"

# Hyperparameter in a list -> required format for GridSearchCV

PARAMETER_GRID = {
    "classifier__C": [
        0.1,
        1.0,
        10.0,
        100.0
    ]
}

LOSS_ITERATIONS = [
    1,
    5,
    10,
    20,
    30,
    50,
    75,
    100,
    150,
    200,
    300,
    500,
    750,
    1000,
    1500,
    2000,
    3000
]

sns.set_theme(style="whitegrid")

# 2. GENERATE TRAINING AND VALIDATION LOSS GRAPHS

def generate_loss_graphs():

    print(
        "\nGenerating Logistic Regression "
        "training and validation loss graphs..."
    )

    df = load_data()

    output_dir = OUTPUT_DIR / MODEL_NAME

    graph_dir = (
        output_dir /
        "graphs" /
        "training_validation_loss"
    )

    graph_dir.mkdir(
        parents=True,
        exist_ok=True
    )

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

    all_loss_results = []

    # ALL EIGHT FEATURE SETS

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
            print(
                f"Warning: Missing features in "
                f"{feature_name}: {missing}"
            )

        if not features:
            raise ValueError(
                f"No usable features found for {feature_name}."
            )

        print("\n" + "=" * 65)
        print("Feature Set:", feature_name)
        print("Features:", features)
        print("=" * 65)

        feature_loss_rows = []

        # FIVE OUTER FOLDS

        for fold_number in range(N_FOLDS):

            print(
                f"\nProcessing fold {fold_number}..."
            )

            test_idx = np.flatnonzero(
                outer_folds == fold_number
            )

            train_idx = np.flatnonzero(
                outer_folds != fold_number
            )

            X_train = X.iloc[train_idx][features]

            X_val = X.iloc[test_idx][features]

            y_train = y.iloc[train_idx]

            y_val = y.iloc[test_idx]

            groups_train = groups.iloc[train_idx]

            # INNER GROUPED HYPERPARAMETER SEARCH

            pipeline = Pipeline([

                (
                    "preprocessing",
                    create_preprocessor(
                        features,
                        scale=True
                    )
                ),

                (
                    "classifier",
                    LogisticRegression(
                        max_iter=3000,
                        class_weight="balanced",
                        solver="lbfgs",
                        random_state=184
                    )
                )

            ])

            inner_cv = StratifiedGroupKFold(
                n_splits=INNER_FOLDS,
                shuffle=True,
                random_state=SEED + fold_number
            )

            # Use the shared dictionary with list values and don't change to scalar values

            search = GridSearchCV(
                estimator=pipeline,
                param_grid=PARAMETER_GRID,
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

            best_C = search.best_params_[
                "classifier__C"
            ]

            print(
                "Selected C:",
                best_C
            )

            # PREPROCESSING
            # Fit preprocessing only on training data.

            preprocessor = create_preprocessor(
                features,
                scale=True
            )

            X_train_transformed = preprocessor.fit_transform(
                X_train
            )

            X_val_transformed = preprocessor.transform(
                X_val
            )

            # LOGISTIC REGRESSION LOSS TRACKING

            model = LogisticRegression(
                C=best_C,
                max_iter=1,
                class_weight="balanced",
                solver="lbfgs",
                random_state=184,
                warm_start=True,
                tol=0
            )

            previous_iteration = 0

            for iteration in LOSS_ITERATIONS:

                additional_iterations = (
                    iteration - previous_iteration
                )

                model.max_iter = additional_iterations

                model.fit(
                    X_train_transformed,
                    y_train
                )

                # Training predictions.
                train_probabilities = model.predict_proba(
                    X_train_transformed
                )

                # Validation predictions.
                val_probabilities = model.predict_proba(
                    X_val_transformed
                )

                # Calculate training log loss.
                training_loss = log_loss(
                    y_train,
                    train_probabilities,
                    labels=model.classes_
                )

                # Calculate validation log loss.
                validation_loss = log_loss(
                    y_val,
                    val_probabilities,
                    labels=model.classes_
                )

                row = {

                    "Feature Set": feature_name,

                    "Fold": fold_number,

                    "Iteration": iteration,

                    "Training Loss": training_loss,

                    "Validation Loss": validation_loss,

                    "C": best_C

                }

                feature_loss_rows.append(row)

                all_loss_results.append(row)

                print(
                    f"Iteration {iteration:4d} | "
                    f"Training Loss: {training_loss:.6f} | "
                    f"Validation Loss: {validation_loss:.6f}"
                )

                previous_iteration = iteration

        # CALCULATE MEAN AND STANDARD DEVIATION

        feature_df = pd.DataFrame(
            feature_loss_rows
        )

        mean_loss = (
            feature_df
            .groupby("Iteration")
            .agg({
                "Training Loss": ["mean", "std"],
                "Validation Loss": ["mean", "std"]
            })
        )

        iterations = mean_loss.index.to_numpy()

        train_mean = mean_loss[
            ("Training Loss", "mean")
        ].to_numpy()

        train_std = mean_loss[
            ("Training Loss", "std")
        ].fillna(0).to_numpy()

        val_mean = mean_loss[
            ("Validation Loss", "mean")
        ].to_numpy()

        val_std = mean_loss[
            ("Validation Loss", "std")
        ].fillna(0).to_numpy()

        # INDIVIDUAL LOSS GRAPH

        plt.figure(figsize=(11, 7))

        # Training loss.
        plt.plot(
            iterations,
            train_mean,
            color="steelblue",
            marker="o",
            linewidth=2,
            label="Training Loss"
        )

        plt.fill_between(
            iterations,
            np.maximum(0, train_mean - train_std),
            train_mean + train_std,
            color="steelblue",
            alpha=0.15
        )

        # Validation loss.
        plt.plot(
            iterations,
            val_mean,
            color="darkorange",
            marker="s",
            linewidth=2,
            label="Validation Loss"
        )

        plt.fill_between(
            iterations,
            np.maximum(0, val_mean - val_std),
            val_mean + val_std,
            color="darkorange",
            alpha=0.15
        )

        plt.xlabel(
            "Number of Iterations",
            fontsize=12
        )

        plt.ylabel(
            "Multiclass Log Loss",
            fontsize=12
        )

        plt.title(
            f"Logistic Regression: Training vs Validation Loss\n"
            f"{feature_name}",
            fontsize=14
        )

        plt.legend(fontsize=11)

        plt.grid(alpha=0.3)

        plt.tight_layout()

        filename = (
            feature_name.lower() +
            "_training_validation_loss.png"
        )

        plt.savefig(
            graph_dir / filename,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

        print(
            "\nSaved:",
            graph_dir / filename
        )

    # SAVE LOSS RESULTS TO CSV

    loss_df = pd.DataFrame(
        all_loss_results
    )

    loss_df.to_csv(
        output_dir / "training_validation_loss.csv",
        index=False
    )

    print(
        "\nSaved training and validation loss CSV."
    )

    # COMBINED GRAPH: ALL EIGHT FEATURE SETS

    fig, axes = plt.subplots(
        4,
        2,
        figsize=(18, 22)
    )

    axes = axes.flatten()

    for index, feature_name in enumerate(FEATURE_SETS):

        subset = loss_df[
            loss_df["Feature Set"] == feature_name
        ]

        grouped = (
            subset
            .groupby("Iteration")
            .agg({
                "Training Loss": "mean",
                "Validation Loss": "mean"
            })
        )

        ax = axes[index]

        # Training loss.
        ax.plot(
            grouped.index,
            grouped["Training Loss"],
            color="steelblue",
            marker="o",
            linewidth=2,
            label="Training Loss"
        )

        # Validation loss.
        ax.plot(
            grouped.index,
            grouped["Validation Loss"],
            color="darkorange",
            marker="s",
            linewidth=2,
            label="Validation Loss"
        )

        ax.set_title(
            feature_name,
            fontsize=11
        )

        ax.set_xlabel("Iterations")

        ax.set_ylabel("Log Loss")

        ax.legend(fontsize=8)

        ax.grid(alpha=0.3)

    plt.suptitle(
        "Logistic Regression: Training vs Validation Loss\n"
        "All Eight Feature Sets",
        fontsize=17,
        y=1.01
    )

    plt.tight_layout()

    plt.savefig(
        graph_dir /
        "all_feature_sets_training_validation_loss.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("\n" + "=" * 65)

    print(
        "ALL TRAINING AND VALIDATION LOSS GRAPHS GENERATED"
    )

    print("=" * 65)

    print("\nGraphs saved to:")
    print(graph_dir)

# 3. MAIN EXPERIMENT

def main():

    print(
        "\nStarting Logistic Regression experiments..."
    )

    estimator = LogisticRegression(
        max_iter=3000,
        class_weight="balanced",
        solver="lbfgs",
        random_state=184
    )

    run_experiment(
        model_name="logistic_regression",
        estimator=estimator,
        parameter_grid=PARAMETER_GRID,
        scale=True
    )

    # GENERATE ADDITIONAL LOSS GRAPHS

    generate_loss_graphs()

# Main script
if __name__ == "__main__":

    main()
