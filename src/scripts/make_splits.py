# Make data/splits/folds.csv: python src/scripts/make_splits.py
# 5 folds, grouped by patient (no patient in two folds) and balanced by diagnosis.
# This was run ONCE and the file is committed. Every model uses these folds, so don't regenerate it.

from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
FOLDS_CSV = DATA_DIR / "splits" / "folds.csv"

if FOLDS_CSV.exists():
    raise SystemExit(f"{FOLDS_CSV} already exists. Delete it first only if the team agrees to new folds.")

df = pd.read_csv(DATA_DIR / "raw" / "metadata.csv")
folds = df[["img_id", "patient_id", "diagnostic"]].copy()
splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=184)
for k, (_, test_idx) in enumerate(splitter.split(df, df["diagnostic"], groups=df["patient_id"])):
    folds.loc[test_idx, "fold"] = k
folds["fold"] = folds["fold"].astype(int)

FOLDS_CSV.parent.mkdir(exist_ok=True)
folds.to_csv(FOLDS_CSV, index=False)

# Sanity checks: no patient in two folds, and the class counts per fold
print(f"Wrote {FOLDS_CSV}")
print(f"Patients in more than one fold: {(folds.groupby('patient_id')['fold'].nunique() > 1).sum()}")
print(pd.crosstab(folds["fold"], folds["diagnostic"]))
