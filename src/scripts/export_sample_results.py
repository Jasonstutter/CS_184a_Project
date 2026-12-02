# Copy what project.ipynb needs into data/sample/: python src/scripts/export_sample_results.py
# Run it after retraining any stage. project.ipynb only reads data/sample/ and models/, since
# results/ and data/raw/ aren't part of the submission.

import shutil

import pandas as pd

from cnn_model.data import ROOT
from metadata_model.data import load_metadata

SAMPLE_DIR = ROOT / "data" / "sample"

# The 8 metadata features for the 60 sample images
sample_ids = pd.read_csv(SAMPLE_DIR / "sample_images.csv")["img_id"]
load_metadata().loc[sample_ids].reset_index().to_csv(SAMPLE_DIR / "sample_metadata.csv", index=False)

# Each stage's out-of-fold predictions
for stage in ["cnn", "metadata", "fusion"]:
    shutil.copy(ROOT / "results" / stage / "oof_predictions.csv", SAMPLE_DIR / f"{stage}_oof_predictions.csv")

# The course limit for the submitted data is 5 MB
size = sum(f.stat().st_size for f in SAMPLE_DIR.rglob("*") if f.is_file()) / 1e6
print(f"Wrote sample results to {SAMPLE_DIR}. data/sample/ is now {size:.2f} MB (limit 5 MB)")
