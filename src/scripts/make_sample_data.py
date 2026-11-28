"""Export the small image sample that project.ipynb runs on (course limit: 5 MB of data).

Picks up to N images per class from fold 0's TEST set (the fold-0 model never trained on
them), saves them as JPEGs from the 256px cache, and writes a labels CSV:

    data/sample/images/<img_id stem>.jpg
    data/sample/sample_images.csv      (img_id, file, patient_id, diagnostic, fold)

    python src/scripts/make_sample_data.py            # 10 per class (~1.2 MB)
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
FOLDS_CSV = ROOT / "data" / "splits" / "folds.csv"
CACHE_DIR = ROOT / "data" / "processed" / "images_256"
OUT_DIR = ROOT / "data" / "sample"
SAMPLE_FOLD = 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--per-class", type=int, default=10)
    p.add_argument("--quality", type=int, default=90)
    args = p.parse_args()

    folds = pd.read_csv(FOLDS_CSV)
    test = folds[folds["fold"] == SAMPLE_FOLD]
    idx = [i for _, g in test.groupby("diagnostic")
           for i in g.sample(min(len(g), args.per_class), random_state=184).index]
    sample = test.loc[idx].sort_values(["diagnostic", "img_id"]).reset_index(drop=True)

    img_dir = OUT_DIR / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    for old in img_dir.glob("*.jpg"):
        old.unlink()
    sample["file"] = "images/" + sample["img_id"].str.replace(".png", ".jpg", regex=False)
    for img_id, file in zip(sample["img_id"], sample["file"]):
        with Image.open(CACHE_DIR / img_id) as im:
            im.convert("RGB").save(OUT_DIR / file, quality=args.quality)
    sample[["img_id", "file", "patient_id", "diagnostic", "fold"]].to_csv(OUT_DIR / "sample_images.csv", index=False)

    size = sum(f.stat().st_size for f in OUT_DIR.rglob("*") if f.is_file())
    print(sample["diagnostic"].value_counts().sort_index().to_string())
    print(f"Wrote {len(sample)} images to {OUT_DIR} ({size / 1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
