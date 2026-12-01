"""Copy the metadata and fusion results that project.ipynb shows into data/sample/.

project.ipynb must run from data/sample/ and models/ alone (results/ and data/raw/ are not in
the submission), so this exports the small files it reads. Run it after
`python -m metadata_model.train` and `python -m fusion.train`:

    python src/scripts/export_sample_results.py

Writes to data/sample/:
    sample_metadata.csv            the 8 metadata features for the 60 sample images
    metadata_oof_predictions.csv   the metadata model's out-of-fold predictions (with probabilities)
    metadata_model_comparison.csv  every metadata family x fold (validation / test metrics)
    fusion_oof_predictions.csv     every fusion method's out-of-fold predicted class, one column each
    fusion_comparison.csv          every fusion method x fold (chosen params, test metrics)
    fusion_bootstrap.csv           the patient-level bootstrap intervals
(The CNN's files there, cnn_oof_predictions.csv etc., are copied when the CNN is retrained.)
"""

import shutil
import sys

import pandas as pd

from cnn_model.data import ROOT
from fusion.evaluate import load_oof_table
from metadata_model.data import FEATURES, load_metadata

SAMPLE_DIR = ROOT / "data" / "sample"
META_DIR = ROOT / "results" / "metadata"
FUSION_DIR = ROOT / "results" / "fusion"
SIZE_LIMIT_MB = 5  # course limit for the submitted data


def main() -> int:
    sample = pd.read_csv(SAMPLE_DIR / "sample_images.csv")
    meta = load_metadata()
    missing = set(sample["img_id"]) - set(meta.index)
    if missing:
        raise ValueError(f"{len(missing)} sample images have no metadata row, e.g. {sorted(missing)[:3]}")
    meta.loc[sample["img_id"], FEATURES].reset_index().to_csv(SAMPLE_DIR / "sample_metadata.csv", index=False)

    shutil.copy(META_DIR / "oof_predictions.csv", SAMPLE_DIR / "metadata_oof_predictions.csv")
    shutil.copy(META_DIR / "model_comparison.csv", SAMPLE_DIR / "metadata_model_comparison.csv")

    load_oof_table(FUSION_DIR).to_csv(SAMPLE_DIR / "fusion_oof_predictions.csv", index=False)
    shutil.copy(FUSION_DIR / "comparison.csv", SAMPLE_DIR / "fusion_comparison.csv")
    shutil.copy(FUSION_DIR / "bootstrap.csv", SAMPLE_DIR / "fusion_bootstrap.csv")

    size = sum(f.stat().st_size for f in SAMPLE_DIR.rglob("*") if f.is_file()) / 1e6
    print(f"Wrote sample results to {SAMPLE_DIR}; data/sample/ is now {size:.2f} MB")
    if size > SIZE_LIMIT_MB:
        print(f"WARNING: over the {SIZE_LIMIT_MB} MB submission limit")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
