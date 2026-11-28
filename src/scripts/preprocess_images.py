"""Resize every image in data/raw/images/ once and cache it in data/processed/images_256/.

The raw photos come in ~1,450 different sizes (433px to 2268px+, many RGBA), which makes
decoding them every epoch slow. This converts each to RGB and resizes so the SHORTER side
is 256px (aspect ratio kept; the images are already near-square). Training then takes
random 224px crops from these.

    python src/scripts/preprocess_images.py            # skips images already done
    python src/scripts/preprocess_images.py --force    # redo everything
    python src/scripts/preprocess_images.py --short-side 366   # for 320px training -> images_366/
"""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image
from tqdm import tqdm

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
RAW_IMAGES = DATA_DIR / "raw" / "images"


def process(src: Path, out_dir: Path, short_side: int) -> None:
    with Image.open(src) as im:
        im = im.convert("RGB")
        w, h = im.size
        scale = short_side / min(w, h)
        im = im.resize((round(w * scale), round(h * scale)), Image.Resampling.LANCZOS)
        im.save(out_dir / src.name)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true", help="Reprocess images already cached")
    parser.add_argument("--short-side", type=int, default=256)
    args = parser.parse_args()
    OUT_DIR = DATA_DIR / "processed" / f"images_{args.short_side}"

    srcs = sorted(RAW_IMAGES.glob("*.png"))
    if not srcs:
        print(f"No images in {RAW_IMAGES}. See 'Get the data' in the README.")
        return 1
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    todo = srcs if args.force else [p for p in srcs if not (OUT_DIR / p.name).exists()]
    print(f"{len(srcs)} raw images, {len(todo)} to process -> {OUT_DIR}")

    with ProcessPoolExecutor() as pool:
        jobs = pool.map(process, todo, [OUT_DIR] * len(todo), [args.short_side] * len(todo), chunksize=16)
        list(tqdm(jobs, total=len(todo)))

    print(f"Done. {len(list(OUT_DIR.glob('*.png')))} images in {OUT_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
