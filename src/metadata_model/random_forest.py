
"""
PAD-UFES-20 Random Forest metadata experiments.

Run from project root:
    python src/metadata_model/random_forest.py
"""

from sklearn.ensemble import RandomForestClassifier

from metadata_utils import run_experiment


def main():

    print("\nStarting Random Forest experiments...")

    estimator = RandomForestClassifier(
        class_weight="balanced",
        random_state=184,
        n_jobs=-1
    )

    parameter_grid = [

        {
            "classifier__n_estimators": [200],
            "classifier__max_depth": [None],
            "classifier__min_samples_leaf": [1]
        },

        {
            "classifier__n_estimators": [300],
            "classifier__max_depth": [None],
            "classifier__min_samples_leaf": [1]
        },

        {
            "classifier__n_estimators": [500],
            "classifier__max_depth": [None],
            "classifier__min_samples_leaf": [1]
        },

        {
            "classifier__n_estimators": [200],
            "classifier__max_depth": [10],
            "classifier__min_samples_leaf": [1]
        },

        {
            "classifier__n_estimators": [300],
            "classifier__max_depth": [10],
            "classifier__min_samples_leaf": [2]
        },

        {
            "classifier__n_estimators": [300],
            "classifier__max_depth": [20],
            "classifier__min_samples_leaf": [1]
        },

        {
            "classifier__n_estimators": [300],
            "classifier__max_depth": [20],
            "classifier__min_samples_leaf": [3]
        },

        {
            "classifier__n_estimators": [500],
            "classifier__max_depth": [20],
            "classifier__min_samples_leaf": [2]
        }

    ]

    run_experiment(
        model_name="random_forest",
        estimator=estimator,
        parameter_grid=parameter_grid,
        scale=False
    )


if __name__ == "__main__":
    main()
