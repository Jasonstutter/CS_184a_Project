
"""
PAD-UFES-20 Support Vector Machine metadata experiments.

Run from project root:
    python src/metadata_model/svm.py
"""

from sklearn.svm import SVC

from metadata_utils import run_experiment


def main():

    print("\nStarting Support Vector Machine experiments...")

    estimator = SVC(
        class_weight="balanced",
        random_state=184
    )

    parameter_grid = [

        {
            "classifier__kernel": ["linear"],
            "classifier__C": [0.1]
        },

        {
            "classifier__kernel": ["linear"],
            "classifier__C": [1.0]
        },

        {
            "classifier__kernel": ["linear"],
            "classifier__C": [10.0]
        },

        {
            "classifier__kernel": ["rbf"],
            "classifier__C": [0.1],
            "classifier__gamma": ["scale"]
        },

        {
            "classifier__kernel": ["rbf"],
            "classifier__C": [1.0],
            "classifier__gamma": ["scale"]
        },

        {
            "classifier__kernel": ["rbf"],
            "classifier__C": [10.0],
            "classifier__gamma": ["scale"]
        },

        {
            "classifier__kernel": ["rbf"],
            "classifier__C": [1.0],
            "classifier__gamma": [0.01]
        },

        {
            "classifier__kernel": ["rbf"],
            "classifier__C": [10.0],
            "classifier__gamma": [0.01]
        }

    ]

    run_experiment(
        model_name="svm",
        estimator=estimator,
        parameter_grid=parameter_grid,
        scale=True
    )


if __name__ == "__main__":
    main()
