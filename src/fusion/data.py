"""Inputs for fusion: the CNN's and the metadata model's outputs for one fold, joined on img_id.

Typical use for test fold k:

    from fusion.data import load_fold

    fd = load_fold(k)
    fd.cnn_probs[fd.is_val], fd.meta_probs[fd.is_val], fd.y[fd.is_val]   # what fusion fits on
    fd.embeddings, fd.meta_X                                             # intermediate fusion

Every array has one row per image (all 2,298), in the order of the CNN's fold{k}_outputs.npz.
fd.split says which rows were train / val / test for fold k's base models. Fusion models are
fit on the val rows only (the CNN is overconfident on its own train rows) and scored on test.

meta_X is the 8 metadata features encoded by metadata_model.data.make_preprocessor(), fit on
the train rows exactly as the metadata model's own pipeline was.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from cnn_model.data import CLASSES, ROOT
from metadata_model.data import FEATURES, get_fold_data, load_metadata, make_preprocessor

CNN_DIR = ROOT / "results" / "cnn"
META_DIR = ROOT / "results" / "metadata"


@dataclass
class FoldData:
    k: int
    img_id: np.ndarray      # [N] image file names
    patient_id: np.ndarray  # [N] used to group the cross-validation inside val
    split: np.ndarray       # [N] "train" / "val" / "test" for fold k
    y: np.ndarray           # [N] int labels, CLASSES order
    cnn_probs: np.ndarray   # [N, 6]
    meta_probs: np.ndarray  # [N, 6]
    embeddings: np.ndarray  # [N, 2048] float32, the CNN's pooled features
    meta_X: np.ndarray      # [N, n_meta] encoded metadata features
    meta_names: list        # column names of meta_X
    meta_pre: object        # the fitted preprocessor that made meta_X (reused by the demo)

    @property
    def is_train(self):
        return self.split == "train"

    @property
    def is_val(self):
        return self.split == "val"

    @property
    def is_test(self):
        return self.split == "test"


def _load_npz(path):
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; see the README section 'What you need for each part'")
    return np.load(path, allow_pickle=True)


def load_fold(k: int, meta=None) -> FoldData:
    """Load and check both stages' outputs for fold k (see the module docstring)."""
    cnn = _load_npz(CNN_DIR / f"fold{k}_outputs.npz")
    met = _load_npz(META_DIR / f"fold{k}_outputs.npz")

    img_id = cnn["img_id"].astype(str)
    if "classes" in cnn.files and list(cnn["classes"]) != CLASSES:
        raise ValueError(f"fold {k}: CNN class order {list(cnn['classes'])} != {CLASSES}")

    # Put the metadata rows in the CNN's order, then check the two stages agree row by row.
    met_pos = {i: n for n, i in enumerate(met["img_id"].astype(str))}
    if len(met_pos) != len(img_id) or set(met_pos) != set(img_id):
        raise ValueError(f"fold {k}: the CNN and metadata outputs cover different images")
    order = np.array([met_pos[i] for i in img_id])
    split = cnn["split"].astype(str)
    y = cnn["label"].astype(int)
    if (met["split"].astype(str)[order] != split).any():
        raise ValueError(f"fold {k}: the CNN and metadata outputs disagree on train/val/test")
    if (met["label"].astype(int)[order] != y).any():
        raise ValueError(f"fold {k}: the CNN and metadata outputs disagree on labels")

    # Encoded metadata features, preprocessor fit on the train rows (as in the metadata model).
    train, val, test = get_fold_data(k, load_metadata() if meta is None else meta)
    rows = (train.assign(split="train"), val.assign(split="val"), test.assign(split="test"))
    by_id = {r.img_id: r for df in rows for r in df.itertuples(index=False)}
    if any(by_id[i].split != s for i, s in zip(img_id, split)):
        raise ValueError(f"fold {k}: the outputs' train/val/test split differs from get_fold_split({k})")
    pre = make_preprocessor().fit(train[FEATURES])
    ordered = pd.DataFrame([by_id[i]._asdict() for i in img_id])

    return FoldData(
        k=k,
        img_id=img_id,
        patient_id=ordered["patient_id"].to_numpy(),
        split=split,
        y=y,
        cnn_probs=cnn["probs"].astype(np.float64),
        meta_probs=met["probs"].astype(np.float64)[order],
        embeddings=cnn["embeddings"].astype(np.float32),
        meta_X=pre.transform(ordered[FEATURES]).astype(np.float64),
        meta_names=list(pre.get_feature_names_out()),
        meta_pre=pre,
    )
