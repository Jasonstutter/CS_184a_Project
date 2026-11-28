"""Image data for the CNN: labels, per-fold train/val/test splits, transforms, Dataset.

Everything comes from data/splits/folds.csv (img_id, patient_id, diagnostic, fold), so the
CNN does not need metadata.csv. Images are read from the resized cache made by
src/scripts/preprocess_images.py.

Typical use for test fold k:

    from cnn_model.data import get_fold_split, LesionDataset, train_transform, eval_transform

    train_df, val_df, test_df = get_fold_split(k)
    train_ds = LesionDataset(train_df, train_transform())
    val_ds = LesionDataset(val_df, eval_transform())
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import Dataset
from torchvision import transforms as T

ROOT = Path(__file__).resolve().parents[2]
FOLDS_CSV = ROOT / "data" / "splits" / "folds.csv"
IMAGE_DIR = ROOT / "data" / "processed" / "images_256"

# Fixed class order: index i in every model's probability output means CLASSES[i].
CLASSES = ["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
CANCER_CLASSES = {"BCC", "MEL", "SCC"}

N_FOLDS = 5
SEED = 184
IMAGE_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_folds() -> pd.DataFrame:
    """folds.csv plus an integer `label` column."""
    df = pd.read_csv(FOLDS_CSV)
    df["label"] = df["diagnostic"].map(CLASS_TO_IDX)
    return df


def get_fold_split(k: int, val_fraction: float = 0.2, seed: int = SEED):
    """Return (train_df, val_df, test_df) for outer test fold k.

    test = fold k (final scoring only). The remaining folds are split into train/val,
    again grouped by patient and stratified by diagnosis, so no patient's images land
    in both train and val. Use val for early stopping and all tuning.
    """
    df = load_folds()
    test_df = df[df["fold"] == k].reset_index(drop=True)
    rest = df[df["fold"] != k].reset_index(drop=True)

    n_splits = round(1 / val_fraction)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed + k)
    train_idx, val_idx = next(sgkf.split(rest, rest["label"], groups=rest["patient_id"]))
    return rest.iloc[train_idx].reset_index(drop=True), rest.iloc[val_idx].reset_index(drop=True), test_df


def class_weights(train_df: pd.DataFrame) -> torch.Tensor:
    """Inverse-frequency weights for nn.CrossEntropyLoss(weight=...); classes are very
    imbalanced (MEL has ~50 images vs ~850 BCC)."""
    counts = np.bincount(train_df["label"], minlength=len(CLASSES)).astype(float)
    weights = counts.sum() / (len(CLASSES) * counts)
    return torch.tensor(weights, dtype=torch.float32)


def sample_weights(train_df: pd.DataFrame) -> torch.Tensor:
    """Per-image weights for WeightedRandomSampler so every class is drawn equally often
    (alternative to class-weighted loss)."""
    counts = np.bincount(train_df["label"], minlength=len(CLASSES)).astype(float)
    return torch.tensor(1.0 / counts[train_df["label"].to_numpy()], dtype=torch.double)


def train_transform(size: int = IMAGE_SIZE) -> T.Compose:
    # Lesions have no canonical orientation, so flips and rotations are safe.
    return T.Compose([
        T.RandomResizedCrop(size, scale=(0.6, 1.0)),
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(),
        T.RandomRotation(30),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def eval_transform(size: int = IMAGE_SIZE) -> T.Compose:
    # Cached images have short side = size * 256/224, so this crop keeps the same framing.
    return T.Compose([
        T.Resize(round(size * 256 / 224)),
        T.CenterCrop(size),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class LesionDataset(Dataset):
    """Yields (image_tensor, label, img_id). img_id is returned so predictions and
    embeddings can be saved keyed by image for the fusion stage."""

    def __init__(self, df: pd.DataFrame, transform, image_dir: Path = IMAGE_DIR):
        self.img_ids = df["img_id"].tolist()
        self.labels = df["label"].tolist()
        self.transform = transform
        self.image_dir = Path(image_dir)
        missing = [i for i in self.img_ids if not (self.image_dir / i).exists()]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} images missing from {self.image_dir} (e.g. {missing[0]}). "
                "Run: python src/scripts/preprocess_images.py")

    def __len__(self) -> int:
        return len(self.img_ids)

    def __getitem__(self, i):
        with Image.open(self.image_dir / self.img_ids[i]) as im:
            x = self.transform(im.convert("RGB"))
        return x, self.labels[i], self.img_ids[i]
