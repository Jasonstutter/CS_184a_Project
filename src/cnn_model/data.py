from pathlib import Path

import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import Dataset
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[2]
FOLDS_CSV = ROOT / "data" / "splits" / "folds.csv"
IMAGE_DIR = ROOT / "data" / "processed" / "images_256"

# Index i of every model's probability output means CLASSES[i]
CLASSES = ["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"]
CANCER_CLASSES = ["BCC", "MEL", "SCC"]

N_FOLDS = 5
SEED = 184


def load_folds():
    df = pd.read_csv(FOLDS_CSV)
    df["label"] = df["diagnostic"].map(CLASSES.index)
    return df


def get_fold_split(k):
    '''Return (train_df, val_df, test_df) for test fold k.'''
    df = load_folds()
    test_df = df[df["fold"] == k].reset_index(drop=True)
    rest = df[df["fold"] != k].reset_index(drop=True)

    # Split the other 4 folds 80/20 into train / val, keeping each patient on one side
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED + k)
    train_idx, val_idx = next(splitter.split(rest, rest["label"], groups=rest["patient_id"]))
    train_df = rest.iloc[train_idx].reset_index(drop=True)
    val_df = rest.iloc[val_idx].reset_index(drop=True)
    return train_df, val_df, test_df


# ImageNet normalization, since the ResNet was pretrained on ImageNet
normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

# Lesions have no "up" direction, so flips and rotations are fine for augmentation
train_transform = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.6, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(30),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
    transforms.ToTensor(),
    normalize,
])

eval_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    normalize,
])


class LesionDataset(Dataset):
    def __init__(self, df, transform):
        self.img_ids = df["img_id"].tolist()
        self.labels = df["label"].tolist()
        self.transform = transform

    def __len__(self):
        return len(self.img_ids)

    def __getitem__(self, i):
        # img_id is returned too so predictions can be saved per image for fusion
        with Image.open(IMAGE_DIR / self.img_ids[i]) as image:
            x = self.transform(image.convert("RGB"))
        return x, self.labels[i], self.img_ids[i]
