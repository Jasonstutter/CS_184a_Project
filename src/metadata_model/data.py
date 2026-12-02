import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from cnn_model.data import ROOT, get_fold_split

METADATA_CSV = ROOT / "data" / "raw" / "metadata.csv"

# The 8 features we use (filled in for every row). "UNK" answers are kept as their own value.
NUMERIC = ["age"]
CATEGORICAL = ["region", "itch", "grew", "hurt", "changed", "bleed", "elevation"]
FEATURES = NUMERIC + CATEGORICAL

# These 13 columns are all blank in the same 804 rows, and none of those rows is a cancer,
# so a blank gives away the label. We drop them (see notebooks/metadata.ipynb).
DROPPED_BLANK = [
    "smoke", "drink", "background_father", "background_mother", "pesticide", "gender",
    "skin_cancer_history", "cancer_history", "has_piped_water", "has_sewage_system",
    "fitspatrick", "diameter_1", "diameter_2",
]
# The other columns are ids, the label itself, and biopsed (which also gives away the label)


def load_metadata():
    '''The 8 features from metadata.csv, one row per image, indexed by img_id.'''
    meta = pd.read_csv(METADATA_CSV).set_index("img_id")
    meta = meta[FEATURES].copy()
    meta["age"] = meta["age"].astype(float)
    for col in CATEGORICAL:
        meta[col] = meta[col].astype(str).str.upper()  # e.g. "True" -> "TRUE"
    return meta


def get_fold_data(k):
    '''The CNN's (train, val, test) split for fold k, with the metadata features added.'''
    meta = load_metadata()
    train, val, test = get_fold_split(k)
    return train.join(meta, on="img_id"), val.join(meta, on="img_id"), test.join(meta, on="img_id")


def make_preprocessor():
    '''Standardize age and one-hot encode the rest. Values seen fewer than 5 times are grouped together.'''
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=5, sparse_output=False),
         CATEGORICAL),
    ])
