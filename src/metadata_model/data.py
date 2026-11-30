"""Clinical metadata for the metadata-only models: cleaning, per-fold splits, preprocessing.

Splits come from cnn_model.data.get_fold_split, so for every test fold k the train/val/test
images are exactly the ones the CNN used. Fusion relies on this.

Typical use for test fold k:

    from metadata_model.data import get_fold_data, make_preprocessor, FEATURES

    train, val, test = get_fold_data(k)
    pre = make_preprocessor()
    X_train = pre.fit_transform(train[FEATURES])

Why only 8 of the 21 clinical features. 804 of the 2,298 rows have every field in
DROPPED_BLANK left blank, and none of those rows is a cancer (BCC, MEL, SCC): the blanks
follow the dataset's biopsy protocol, so "blank" stands in for `biopsed`, which gives away
the label. Imputing does not hide it (13 fields all at the typical value is still a
pattern), so those columns are dropped. See notebooks/metadata_1_preprocessing.ipynb.
"""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from cnn_model.data import CLASSES, ROOT, get_fold_split

METADATA_CSV = ROOT / "data" / "raw" / "metadata.csv"

# The features used: filled in for every row. Symptom columns can hold "UNK", kept as a value.
NUMERIC = ["age"]
CATEGORICAL = ["region", "itch", "grew", "hurt", "changed", "bleed", "elevation"]
FEATURES = NUMERIC + CATEGORICAL

# Blank together in the same 804 non-cancer rows -> dropped (label leakage, see above).
DROPPED_BLANK = [
    "smoke", "drink", "background_father", "background_mother", "pesticide", "gender",
    "skin_cancer_history", "cancer_history", "has_piped_water", "has_sewage_system",
    "fitspatrick", "diameter_1", "diameter_2",
]
# Never features: linking ids, the label, and biopsed (gives away the label).
NOT_FEATURES = ["patient_id", "lesion_id", "img_id", "diagnostic", "biopsed"]


def load_metadata() -> pd.DataFrame:
    """The 8 features from metadata.csv, cleaned, indexed by img_id."""
    meta = pd.read_csv(METADATA_CSV)
    if meta["img_id"].duplicated().any():
        raise ValueError("duplicate img_id in metadata.csv")
    if meta[FEATURES].isna().any().any():
        raise ValueError("unexpected blanks in the always-recorded features")

    out = pd.DataFrame(index=meta["img_id"])
    out["age"] = meta["age"].astype(float).to_numpy()
    for col in CATEGORICAL:
        out[col] = meta[col].astype(str).str.upper().to_numpy()  # e.g. "True" -> "TRUE"
    return out


def get_fold_data(k: int, meta: pd.DataFrame | None = None):
    """(train, val, test) DataFrames for outer test fold k: the CNN's split for that fold,
    joined to the cleaned features. Each has img_id, patient_id, diagnostic, label + FEATURES."""
    meta = load_metadata() if meta is None else meta
    parts = []
    for split_df in get_fold_split(k):
        joined = split_df.join(meta, on="img_id", how="left")
        if joined["region"].isna().any():
            raise ValueError(f"fold {k}: some images in folds.csv have no metadata.csv row")
        parts.append(joined)
    return tuple(parts)


def make_preprocessor() -> ColumnTransformer:
    """age: standardized. Categorical: one-hot; levels with < 5 training rows (e.g. "UNK")
    are pooled, and levels unseen in training are ignored. Fit on training rows only (it is
    the first step of every model pipeline)."""
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=5,
                              sparse_output=False), CATEGORICAL),
    ])
