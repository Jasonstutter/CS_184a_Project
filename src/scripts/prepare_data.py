# Unpack the PAD-UFES-20 download into data/raw/: python src/scripts/prepare_data.py
# First put the zip from Mendeley ("Download All") in data/raw/.
# Makes data/raw/metadata.csv and data/raw/images/ (2,298 .png files in one folder).

import shutil
import zipfile
from pathlib import Path

import pandas as pd

RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"
IMAGES_DIR = RAW_DIR / "images"
TEMP_DIR = RAW_DIR / "_extract"

zips = list(RAW_DIR.glob("*.zip"))
if len(zips) != 1:
    raise SystemExit(f"Put exactly one downloaded .zip file in {RAW_DIR} (found {len(zips)})")

# Extract the download, then keep extracting the zips inside it (the images come as several zips)
print(f"Extracting {zips[0].name} ...")
shutil.rmtree(TEMP_DIR, ignore_errors=True)
with zipfile.ZipFile(zips[0]) as zf:
    zf.extractall(TEMP_DIR)
inner_zips = list(TEMP_DIR.rglob("*.zip"))
while inner_zips:
    for z in inner_zips:
        print(f"  extracting {z.name}")
        with zipfile.ZipFile(z) as zf:
            zf.extractall(z.with_suffix(""))
        z.unlink()
    inner_zips = list(TEMP_DIR.rglob("*.zip"))

# Copy metadata.csv and move every image into one folder (skipping macOS "._" junk files)
shutil.copy(next(TEMP_DIR.rglob("metadata.csv")), RAW_DIR / "metadata.csv")
IMAGES_DIR.mkdir(exist_ok=True)
for png in TEMP_DIR.rglob("*.png"):
    if not png.name.startswith("._"):
        shutil.move(png, IMAGES_DIR / png.name)
shutil.rmtree(TEMP_DIR)

# Check that every metadata row has its image
meta = pd.read_csv(RAW_DIR / "metadata.csv")
on_disk = {p.name for p in IMAGES_DIR.glob("*.png")}
missing = set(meta["img_id"]) - on_disk
print(f"metadata rows: {len(meta)}, images: {len(on_disk)} (expected 2298), rows without an image: {len(missing)}")
if missing or len(on_disk) != 2298:
    print("WARNING: the dataset looks incomplete. Download it again and rerun.")
else:
    print(f"Done. The data is in {RAW_DIR}")
