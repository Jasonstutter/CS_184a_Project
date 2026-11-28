"""Unpack the PAD-UFES-20 download into data/raw/ and verify it.

Usage (from the repo root, any OS):
    python src/scripts/prepare_data.py path/to/downloaded.zip
    python src/scripts/prepare_data.py path/to/already/extracted/folder

Handles the nested zips Mendeley ships (a zip containing image zips), then produces:
    data/raw/metadata.csv
    data/raw/images/PAT_<patient>_<lesion>_<n>.png   (flat folder, 2,298 files)
"""

import argparse
import shutil
import sys
import zipfile
from pathlib import Path

import pandas as pd

RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"
IMAGES_DIR = RAW_DIR / "images"
METADATA_CSV = RAW_DIR / "metadata.csv"
EXPECTED_IMAGES = 2298


def extract_nested(src: Path, work: Path) -> None:
    """Extract src (zip or folder) into work, then keep extracting any zips found inside."""
    if src.is_dir():
        shutil.copytree(src, work, dirs_exist_ok=True)
    else:
        with zipfile.ZipFile(src) as zf:
            zf.extractall(work)

    while True:
        pending = list(work.rglob("*.zip"))
        if not pending:
            break
        for z in pending:
            print(f"  extracting {z.name}")
            with zipfile.ZipFile(z) as zf:
                zf.extractall(z.with_suffix(""))
            z.unlink()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help="Downloaded zip, or a folder with the files")
    parser.add_argument("--keep-temp", action="store_true", help="Keep the temporary extract folder")
    args = parser.parse_args()

    if not args.source.exists():
        print(f"Not found: {args.source}")
        return 1

    work = RAW_DIR / "_extract"
    if work.exists():
        shutil.rmtree(work)
    print(f"Extracting {args.source} ...")
    extract_nested(args.source.resolve(), work)

    # Metadata
    csvs = list(work.rglob("metadata.csv"))
    if not csvs:
        print("Could not find metadata.csv in the download.")
        return 1
    shutil.copy2(csvs[0], METADATA_CSV)

    # Images (flatten every .png into one folder; skip macOS resource-fork junk)
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    pngs = [p for p in work.rglob("*.png") if not p.name.startswith("._")]
    for p in pngs:
        shutil.move(str(p), IMAGES_DIR / p.name)

    if not args.keep_temp:
        shutil.rmtree(work)

    # Verify
    meta = pd.read_csv(METADATA_CSV)
    on_disk = {p.name for p in IMAGES_DIR.glob("*.png")}
    missing = set(meta["img_id"]) - on_disk
    print(f"metadata rows: {len(meta)}")
    print(f"images on disk: {len(on_disk)} (expected {EXPECTED_IMAGES})")
    print(f"metadata rows without an image: {len(missing)}")
    if missing or len(on_disk) != EXPECTED_IMAGES:
        print("WARNING: dataset looks incomplete. Re-download and run again.")
        return 1
    print(f"Done. Data is ready in {RAW_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
