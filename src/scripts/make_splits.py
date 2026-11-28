"""Create data/splits/folds.csv (5 folds, grouped by patient, stratified by diagnosis).

Run ONCE, commit the CSV, and never regenerate it: every model must use the same folds.

    python src/scripts/make_splits.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
METADATA_CSV = DATA_DIR / "raw" / "metadata.csv"
FOLDS_CSV = DATA_DIR / "splits" / "folds.csv"
N_FOLDS = 5
SEED = 184


def main() -> int:
    if FOLDS_CSV.exists() and "--force" not in sys.argv:
        print(f"{FOLDS_CSV} already exists. Use --force only if the team agrees to new folds.")
        return 1

    df = pd.read_csv(METADATA_CSV)
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    fold = np.full(len(df), -1, dtype=int)
    for k, (_, test_idx) in enumerate(sgkf.split(df, df["diagnostic"], groups=df["patient_id"])):
        fold[test_idx] = k

    folds = df[["img_id", "patient_id", "diagnostic"]].copy()
    folds["fold"] = fold
    FOLDS_CSV.parent.mkdir(parents=True, exist_ok=True)
    folds.to_csv(FOLDS_CSV, index=False)

    # Sanity checks: no patient in two folds, class balance per fold
    patients_per_fold = folds.groupby("patient_id")["fold"].nunique()
    print(f"Wrote {FOLDS_CSV}")
    print(f"Patients appearing in more than one fold: {(patients_per_fold > 1).sum()}")
    print(folds.pivot_table(index="fold", columns="diagnostic", values="img_id",
                            aggfunc="count", fill_value=0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
