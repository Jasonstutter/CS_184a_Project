# Resize every image once so training doesn't decode the big originals every epoch:
#   python src/scripts/preprocess_images.py
# Each image is converted to RGB and resized so its shorter side is 256 px, then saved to
# data/processed/images_256/. Training takes random 224 px crops from these.

from pathlib import Path

from PIL import Image
from tqdm import tqdm

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
RAW_DIR = DATA_DIR / "raw" / "images"
OUT_DIR = DATA_DIR / "processed" / "images_256"
SHORT_SIDE = 256

OUT_DIR.mkdir(parents=True, exist_ok=True)
images = sorted(RAW_DIR.glob("*.png"))
print(f"{len(images)} images -> {OUT_DIR}")

for path in tqdm(images):
    if (OUT_DIR / path.name).exists():
        continue  # already done
    with Image.open(path) as image:
        image = image.convert("RGB")
        w, h = image.size
        scale = SHORT_SIDE / min(w, h)
        image = image.resize((round(w * scale), round(h * scale)), Image.Resampling.LANCZOS)
        image.save(OUT_DIR / path.name)
