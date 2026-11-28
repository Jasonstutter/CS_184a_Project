"""Train the ResNet-50 on each outer CV fold and save everything later stages need.

    python -m cnn_model.train                    # all 5 folds
    python -m cnn_model.train --folds 0 --epochs 2 --limit 128   # quick smoke test
    python -m cnn_model.train --folds 0 --tag sampler --balance sampler --val-only   # experiment

Experiments (--tag NAME) write to results/cnn_experiments/NAME/ instead. With --val-only the
test fold is never scored, so configurations are compared on validation data only.

Per fold k (test = fold k, train/val = the other folds, split by patient):
  - fine-tune with class-weighted cross-entropy, early stopping on val balanced accuracy
  - keep the best epoch's weights

Outputs (results/cnn/, gitignored):
  fold{k}_weights.pt       best weights, float16 (~47 MB); fold 0 is the one project.ipynb uses
  fold{k}_history.csv      per-epoch train loss / val metrics
  fold{k}_outputs.npz      img_id, split (train/val/test), probs [N,6], embeddings [N,2048]
                           for EVERY image, from fold k's model -> input to fusion for fold k
  oof_predictions.csv      each image's test-fold prediction (one row per image, all folds)
  metrics.json             per-fold and overall test metrics
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from cnn_model.data import (CANCER_CLASSES, CLASSES, ROOT, LesionDataset, class_weights,
                            eval_transform, get_fold_split, load_folds, sample_weights,
                            train_transform)
from cnn_model.model import LesionResNet, get_device

OUT_DIR = ROOT / "results" / "cnn"  # main run; experiments use results/cnn_experiments/<tag>/
CANCER_IDX = [CLASSES.index(c) for c in sorted(CANCER_CLASSES)]


def compute_metrics(y_true, probs) -> dict:
    y_pred = probs.argmax(1)
    cancer_true = np.isin(y_true, CANCER_IDX)
    cancer_pred = np.isin(y_pred, CANCER_IDX)
    per_class = recall_score(y_true, y_pred, labels=range(len(CLASSES)), average=None, zero_division=0)
    return {
        "balanced_acc": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "accuracy": float((y_true == y_pred).mean()),
        "cancer_sensitivity": float((cancer_pred & cancer_true).sum() / cancer_true.sum()),
        "cancer_specificity": float((~cancer_pred & ~cancer_true).sum() / (~cancer_true).sum()),
        "recall": {c: float(r) for c, r in zip(CLASSES, per_class)},
    }


@torch.no_grad()
def predict(model, loader, device, with_embeddings=False, tta=False):
    """Softmax probs (and pooled embeddings). tta=True averages over the 4 flip variants."""
    model.eval()
    probs, embs, ids = [], [], []
    for x, _, img_id in loader:
        x = x.to(device, non_blocking=True)
        views = [x, x.flip(3), x.flip(2), x.flip(2).flip(3)] if tta else [x]
        es = [model.embed(v) for v in views]
        e = torch.stack(es).mean(0)
        probs.append(torch.stack([torch.softmax(model.head(ei), 1) for ei in es]).mean(0).float().cpu())
        if with_embeddings:
            embs.append(e.float().cpu())
        ids += list(img_id)
    probs = torch.cat(probs).numpy()
    return (probs, torch.cat(embs).numpy() if with_embeddings else None, ids)


def train_fold(k: int, args, device) -> dict:
    train_df, val_df, test_df = get_fold_split(k)
    if args.limit:
        train_df, val_df, test_df = (d.sample(min(len(d), args.limit), random_state=0)
                                     for d in (train_df, val_df, test_df))
    print(f"\n=== Fold {k}: train {len(train_df)}  val {len(val_df)}  test {len(test_df)} ===")

    out_dir = ROOT / "results" / "cnn_experiments" / args.tag if args.tag else OUT_DIR
    cache = ROOT / "data" / "processed" / f"images_{round(args.image_size * 256 / 224)}"
    dl = dict(batch_size=args.batch_size, num_workers=args.workers,
              persistent_workers=args.workers > 0, pin_memory=False)
    train_ds = LesionDataset(train_df, train_transform(args.image_size), image_dir=cache)
    if args.balance == "sampler":
        sampler = WeightedRandomSampler(sample_weights(train_df), num_samples=len(train_df), replacement=True)
        train_loader = DataLoader(train_ds, sampler=sampler, drop_last=True, **dl)
    else:
        train_loader = DataLoader(train_ds, shuffle=True, drop_last=True, **dl)
    val_loader = DataLoader(LesionDataset(val_df, eval_transform(args.image_size), image_dir=cache), **dl)

    torch.manual_seed(args.seed + k)
    model = LesionResNet(pretrained=True, dropout=args.dropout).to(device)
    model = model.to(memory_format=torch.channels_last)

    # Lower LR for the pretrained backbone than for the new head.
    opt = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": args.lr},
        {"params": model.head.parameters(), "lr": args.lr * 10},
    ], weight_decay=args.weight_decay)
    total = args.epochs * len(train_loader)
    warmup = len(train_loader)  # 1 epoch linear warmup, then cosine decay
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warmup if s < warmup else 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, total - warmup))))
    weight = class_weights(train_df).to(device) if args.balance == "weights" else None
    loss_fn = nn.CrossEntropyLoss(weight=weight, label_smoothing=0.05)
    scaler = torch.amp.GradScaler(device.type, enabled=args.amp)

    best, best_state, history, bad_epochs = -1.0, None, [], 0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        running = 0.0
        for x, y, _ in train_loader:
            x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            y = y.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=args.amp):
                loss = loss_fn(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            running += loss.item()

        val_probs, _, _ = predict(model, val_loader, device, tta=args.tta)
        m = compute_metrics(val_df["label"].to_numpy(), val_probs)
        row = {"epoch": epoch, "train_loss": running / len(train_loader), "val_balanced_acc": m["balanced_acc"],
               "val_macro_f1": m["macro_f1"], "val_cancer_sens": m["cancer_sensitivity"], "sec": time.time() - t0}
        history.append(row)
        improved = m["balanced_acc"] > best
        print(f"  ep {epoch:2d}  loss {row['train_loss']:.3f}  val bal_acc {m['balanced_acc']:.3f}  "
              f"f1 {m['macro_f1']:.3f}  ({row['sec']:.0f}s){'  *' if improved else ''}", flush=True)
        if improved:
            best, bad_epochs = m["balanced_acc"], 0
            best_state = {n: t.detach().cpu().clone() for n, t in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"  early stop (best val bal_acc {best:.3f})")
                break

    model.load_state_dict(best_state)
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(out_dir / f"fold{k}_history.csv", index=False)
    torch.save({n: t.half() if t.is_floating_point() else t for n, t in best_state.items()},
               out_dir / f"fold{k}_weights.pt")
    best_row = max(history, key=lambda r: r["val_balanced_acc"])
    result = {"val_balanced_acc": best, "val_macro_f1": best_row["val_macro_f1"],
              "best_epoch": best_row["epoch"], "epochs_run": len(history),
              "sec_per_epoch": float(np.median([r["sec"] for r in history]))}
    if args.val_only:
        return result

    # Probabilities + embeddings for every image from this fold's model (for fusion).
    everything = pd.concat([train_df.assign(split="train"), val_df.assign(split="val"),
                            test_df.assign(split="test")], ignore_index=True)
    all_loader = DataLoader(LesionDataset(everything, eval_transform(args.image_size), image_dir=cache), **dl)
    probs, embs, ids = predict(model, all_loader, device, with_embeddings=True, tta=args.tta)
    assert ids == everything["img_id"].tolist()
    np.savez_compressed(out_dir / f"fold{k}_outputs.npz", img_id=np.array(ids), split=everything["split"].to_numpy(),
                        label=everything["label"].to_numpy(), probs=probs.astype(np.float32),
                        embeddings=embs.astype(np.float16), classes=np.array(CLASSES))

    is_test = (everything["split"] == "test").to_numpy()
    test_metrics = compute_metrics(everything["label"].to_numpy()[is_test], probs[is_test])
    print(f"  TEST fold {k}: bal_acc {test_metrics['balanced_acc']:.3f}  macro_f1 {test_metrics['macro_f1']:.3f}  "
          f"cancer sens {test_metrics['cancer_sensitivity']:.3f} spec {test_metrics['cancer_specificity']:.3f}")
    oof = everything.loc[is_test, ["img_id", "patient_id", "diagnostic", "fold"]].copy()
    oof[[f"prob_{c}" for c in CLASSES]] = probs[is_test]
    oof["pred"] = [CLASSES[i] for i in probs[is_test].argmax(1)]
    return {**result, "test": test_metrics, "oof": oof}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--patience", type=int, default=7)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4, help="backbone LR (head uses 10x)")
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=184)
    p.add_argument("--limit", type=int, default=0, help="subsample each split (smoke tests only)")
    p.add_argument("--image-size", type=int, default=224, help="crop size; needs images_<size*256/224> cache")
    p.add_argument("--balance", choices=["weights", "sampler"], default="weights",
                   help="class-weighted loss, or a class-balanced sampler with plain loss")
    p.add_argument("--tta", action="store_true", help="flip test-time augmentation at evaluation")
    p.add_argument("--amp", action="store_true", help="float16 mixed precision")
    p.add_argument("--tag", default="", help="experiment name -> results/cnn_experiments/<tag>/")
    p.add_argument("--val-only", action="store_true", help="never evaluate on the test fold")
    args = p.parse_args()

    device = get_device()
    print(f"device: {device}")
    results = {k: train_fold(k, args, device) for k in args.folds}

    summary = {f"fold{k}": {kk: vv for kk, vv in r.items() if kk != "oof"} for k, r in results.items()}
    summary["config"] = {kk: vv for kk, vv in vars(args).items()}
    if args.tag:
        out = ROOT / "results" / "cnn_experiments" / args.tag
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
    elif not args.limit and not args.val_only:
        oof = pd.concat([r["oof"] for r in results.values()], ignore_index=True)
        oof.to_csv(OUT_DIR / "oof_predictions.csv", index=False)
        if len(oof) == len(load_folds()):  # all folds done -> pooled out-of-fold metrics
            y = oof["diagnostic"].map(CLASSES.index).to_numpy()
            summary["overall_oof"] = compute_metrics(y, oof[[f"prob_{c}" for c in CLASSES]].to_numpy())
        (OUT_DIR / "metrics.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary.get("overall_oof", summary), indent=2))


if __name__ == "__main__":
    main()
