"""Fold-0 tuning experiments, compared on VALIDATION data only (the test fold is never scored).

    python -m cnn_model.run_experiments

Needs the baseline run (python -m cnn_model.train) to have finished, since it reuses
results/cnn/fold0_weights.pt and fold0_history.csv as the reference point.

  baseline       224px, class-weighted loss  (from the main run, no retraining)
  baseline+tta   same weights, flip test-time augmentation (eval only, no retraining)
  amp            baseline + float16 mixed precision (speed check; kept if not worse)
  sampler        class-balanced sampler instead of class-weighted loss
  res320         320px crops from a 366px cache

Writes results/cnn_experiments/summary.csv. Val has ~368 images (only ~8 MEL), so treat
differences under ~0.03 balanced accuracy as noise.
"""

import json
import subprocess
import sys

import pandas as pd
from torch.utils.data import DataLoader

from cnn_model.data import ROOT, LesionDataset, eval_transform, get_fold_split
from cnn_model.model import get_device, load_model
from cnn_model.train import compute_metrics, predict

EXP_DIR = ROOT / "results" / "cnn_experiments"
BASE_DIR = ROOT / "results" / "cnn"
PY = sys.executable


def run(cmd: list[str]) -> None:
    print("\n$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT)


def train_exp(tag: str, *flags: str) -> dict:
    run([PY, "-u", "-m", "cnn_model.train", "--folds", "0", "--val-only", "--tag", tag, *flags])
    s = json.loads((EXP_DIR / tag / "summary.json").read_text())["fold0"]
    return {"experiment": tag, "flags": " ".join(flags), **{k: s[k] for k in
            ("val_balanced_acc", "val_macro_f1", "best_epoch", "epochs_run", "sec_per_epoch")}}


def main() -> int:
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    rows = []

    hist = pd.read_csv(BASE_DIR / "fold0_history.csv")
    best = hist.loc[hist["val_balanced_acc"].idxmax()]
    rows.append({"experiment": "baseline", "flags": "", "val_balanced_acc": best["val_balanced_acc"],
                 "val_macro_f1": best["val_macro_f1"], "best_epoch": int(best["epoch"]),
                 "epochs_run": len(hist), "sec_per_epoch": float(hist["sec"].iloc[:1].median())})

    # TTA on the existing baseline weights: no training needed.
    device = get_device()
    _, val_df, _ = get_fold_split(0)
    loader = DataLoader(LesionDataset(val_df, eval_transform()), batch_size=32, num_workers=4)
    model = load_model(BASE_DIR / "fold0_weights.pt", device)
    for tta in (False, True):
        m = compute_metrics(val_df["label"].to_numpy(), predict(model, loader, device, tta=tta)[0])
        print(f"baseline weights, tta={tta}: val bal_acc {m['balanced_acc']:.3f}  f1 {m['macro_f1']:.3f}")
    rows.append({"experiment": "baseline+tta", "flags": "--tta (eval only)", "val_balanced_acc": m["balanced_acc"],
                 "val_macro_f1": m["macro_f1"], "best_epoch": rows[0]["best_epoch"]})
    del model

    # Mixed precision: keep it for the remaining runs only if it is faster and not worse.
    amp = train_exp("amp", "--amp")
    rows.append(amp)
    use_amp = (amp["sec_per_epoch"] < 0.85 * rows[0]["sec_per_epoch"]
               and amp["val_balanced_acc"] > rows[0]["val_balanced_acc"] - 0.03)
    extra = ["--amp"] if use_amp else []
    print(f"\nmixed precision {'ON' if use_amp else 'OFF'} for remaining experiments")

    rows.append(train_exp("sampler", "--balance", "sampler", *extra))

    if not (ROOT / "data" / "processed" / "images_366").exists():
        run([PY, "src/scripts/preprocess_images.py", "--short-side", "366"])
    rows.append(train_exp("res320", "--image-size", "320", *extra))

    table = pd.DataFrame(rows)
    table.to_csv(EXP_DIR / "summary.csv", index=False)
    print("\n" + table.to_string(index=False, float_format="%.3f"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
