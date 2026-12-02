# Make the small image sample that project.ipynb runs on: python src/scripts/make_sample_data.py
# Takes 10 images per class from fold 0's test set (the fold 0 model never trained on them)
# and saves them as JPEGs in data/sample/images/, plus a labels file data/sample/sample_images.csv.

from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "data" / "processed" / "images_256"
SAMPLE_DIR = ROOT / "data" / "sample"
PER_CLASS = 10

folds = pd.read_csv(ROOT / "data" / "splits" / "folds.csv")
test = folds[folds["fold"] == 0]
sample = pd.concat([group.sample(PER_CLASS, random_state=184) for _, group in test.groupby("diagnostic")])
sample = sample.sort_values(["diagnostic", "img_id"]).reset_index(drop=True)
sample["file"] = "images/" + sample["img_id"].str.replace(".png", ".jpg")

# Replace any old sample images
image_dir = SAMPLE_DIR / "images"
image_dir.mkdir(parents=True, exist_ok=True)
for old in image_dir.glob("*.jpg"):
    old.unlink()
for img_id, file in zip(sample["img_id"], sample["file"]):
    with Image.open(CACHE_DIR / img_id) as image:
        image.convert("RGB").save(SAMPLE_DIR / file, quality=90)

sample[["img_id", "file", "patient_id", "diagnostic", "fold"]].to_csv(SAMPLE_DIR / "sample_images.csv", index=False)
print(sample["diagnostic"].value_counts().sort_index())
print(f"Wrote {len(sample)} images to {image_dir}")
