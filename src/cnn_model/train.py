# Train the ResNet-50 on each of the 5 folds: python -m cnn_model.train
# Takes about an hour on a GPU. Saves weights, predictions and embeddings to results/cnn/.

import copy
import math
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score
from torch import nn
from torch.utils.data import DataLoader

from cnn_model.data import (CANCER_CLASSES, CLASSES, N_FOLDS, ROOT, SEED, LesionDataset,
                            eval_transform, get_fold_split, train_transform)
from cnn_model.model import LesionResNet, get_device

OUT_DIR = ROOT / "results" / "cnn"

# Hyperparameters
num_epochs = 25
patience = 7          # stop if val balanced accuracy hasn't improved for this many epochs
batch_size = 32
learning_rate = 1e-4  # for the pretrained backbone; the new head uses 10x this
weight_decay = 1e-4
num_workers = 6


def compute_metrics(y_true, probs):
    '''Metrics used by every stage of the project.'''
    y_pred = probs.argmax(axis=1)
    cancer_idx = [CLASSES.index(c) for c in CANCER_CLASSES]
    true_cancer = np.isin(y_true, cancer_idx)
    pred_cancer = np.isin(y_pred, cancer_idx)
    recalls = recall_score(y_true, y_pred, labels=range(len(CLASSES)), average=None, zero_division=0)
    return {
        "balanced_acc": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "accuracy": np.mean(y_true == y_pred),
        "cancer_sensitivity": np.sum(true_cancer & pred_cancer) / np.sum(true_cancer),
        "cancer_specificity": np.sum(~true_cancer & ~pred_cancer) / np.sum(~true_cancer),
        "recall": dict(zip(CLASSES, recalls)),
    }


def flatten_metrics(prefix, metrics):
    '''Turn compute_metrics output into one flat table row, e.g. test_balanced_acc, test_recall_SCC.'''
    row = {}
    for name, value in metrics.items():
        if name == "recall":
            for c in CLASSES:
                row[f"{prefix}_recall_{c}"] = value[c]
        else:
            row[f"{prefix}_{name}"] = value
    return row


def class_weights(train_df):
    '''Inverse class frequency, so rare classes (MEL has ~50 images) count as much as common ones.'''
    counts = np.bincount(train_df["label"], minlength=len(CLASSES))
    weights = counts.sum() / (len(CLASSES) * counts)
    return torch.tensor(weights, dtype=torch.float32)


def predict(model, loader, device):
    '''Return softmax probabilities and 2048-d embeddings as numpy arrays.'''
    model.eval()
    all_probs, all_embeddings = [], []
    with torch.no_grad():
        for x, _, _ in loader:
            embedding = model.embed(x.to(device))
            probs = torch.softmax(model.head(embedding), dim=1)
            all_probs.append(probs.cpu())
            all_embeddings.append(embedding.cpu())
    return torch.cat(all_probs).numpy(), torch.cat(all_embeddings).numpy()


def train_fold(k, device):
    train_df, val_df, test_df = get_fold_split(k)
    print(f"\n=== Fold {k}: train {len(train_df)}  val {len(val_df)}  test {len(test_df)} ===")

    train_loader = DataLoader(LesionDataset(train_df, train_transform), batch_size=batch_size, shuffle=True,
                              drop_last=True, num_workers=num_workers, persistent_workers=True)
    val_loader = DataLoader(LesionDataset(val_df, eval_transform), batch_size=batch_size,
                            num_workers=num_workers, persistent_workers=True)

    torch.manual_seed(SEED + k)
    model = LesionResNet(pretrained=True).to(device)

    # Smaller learning rate for the pretrained backbone than for the new head
    optimizer = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": learning_rate},
        {"params": model.head.parameters(), "lr": learning_rate * 10},
    ], weight_decay=weight_decay)

    # Learning rate schedule: 1 epoch of linear warmup, then cosine decay to 0
    warmup_steps = len(train_loader)
    total_steps = num_epochs * len(train_loader)

    def lr_factor(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / (total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    criterion = nn.CrossEntropyLoss(weight=class_weights(train_df).to(device), label_smoothing=0.05)

    best_acc, best_state, bad_epochs = -1, None, 0
    for epoch in range(1, num_epochs + 1):
        start = time.time()
        model.train()
        total_loss = 0
        for x, y, _ in train_loader:
            x, y = x.to(device), y.to(device)
            loss = criterion(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()

        # Early stopping on validation balanced accuracy
        val_probs, _ = predict(model, val_loader, device)
        val = compute_metrics(val_df["label"].to_numpy(), val_probs)
        train_loss = total_loss / len(train_loader)
        print(f"  epoch {epoch:2d}  loss {train_loss:.3f}  val bal acc {val['balanced_acc']:.3f}  "
              f"val f1 {val['macro_f1']:.3f}  ({time.time() - start:.0f}s)")

        if val["balanced_acc"] > best_acc:
            best_acc, bad_epochs = val["balanced_acc"], 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"  early stop, best val bal acc {best_acc:.3f}")
                break

    # Save the best epoch's weights (as float16, ~47 MB)
    model.load_state_dict(best_state)
    half_state = {name: t.half() if t.is_floating_point() else t for name, t in best_state.items()}
    torch.save(half_state, OUT_DIR / f"fold{k}_weights.pt")

    # Probabilities and embeddings for every image from this fold's model (the input to fusion)
    all_df = pd.concat([train_df.assign(split="train"), val_df.assign(split="val"),
                        test_df.assign(split="test")], ignore_index=True)
    all_loader = DataLoader(LesionDataset(all_df, eval_transform), batch_size=batch_size, num_workers=num_workers)
    probs, embeddings = predict(model, all_loader, device)
    np.savez_compressed(OUT_DIR / f"fold{k}_outputs.npz", img_id=all_df["img_id"].to_numpy(),
                        split=all_df["split"].to_numpy(), label=all_df["label"].to_numpy(),
                        probs=probs.astype(np.float32), embeddings=embeddings.astype(np.float16))

    # Score the test fold
    is_test = (all_df["split"] == "test").to_numpy()
    test = compute_metrics(all_df["label"].to_numpy()[is_test], probs[is_test])
    print(f"  TEST fold {k}: bal acc {test['balanced_acc']:.3f}  macro f1 {test['macro_f1']:.3f}  "
          f"cancer sens {test['cancer_sensitivity']:.3f}  spec {test['cancer_specificity']:.3f}")

    oof = all_df.loc[is_test, ["img_id", "patient_id", "diagnostic", "fold"]].copy()
    oof[[f"prob_{c}" for c in CLASSES]] = probs[is_test]
    oof["pred"] = [CLASSES[i] for i in probs[is_test].argmax(axis=1)]
    return oof


def main():
    device = get_device()
    print(f"Using device: {device}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Out-of-fold predictions: every image scored by the fold model that never trained on it
    oof = pd.concat([train_fold(k, device) for k in range(N_FOLDS)], ignore_index=True)
    oof.to_csv(OUT_DIR / "oof_predictions.csv", index=False)
    y = oof["diagnostic"].map(CLASSES.index).to_numpy()
    m = compute_metrics(y, oof[[f"prob_{c}" for c in CLASSES]].to_numpy())
    print(f"\nAll folds pooled: bal acc {m['balanced_acc']:.3f}  macro f1 {m['macro_f1']:.3f}  "
          f"cancer sens {m['cancer_sensitivity']:.3f}  spec {m['cancer_specificity']:.3f}")


if __name__ == "__main__":
    main()
