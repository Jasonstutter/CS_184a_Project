# Next steps for the team

The CNN (stage 1) is done. This file covers what changed, how to catch up, and what's left
to build. Setup, data download and full CNN details are in the [README](README.md).

## 1. What changed: all code now lives in `src/`

The course submission requires every script and module to be in a `src/` folder, so the
repo now looks like this:

```
src/common/  src/cnn_model/  src/metadata_model/  src/fusion/  src/scripts/
```

After you pull, reinstall the repo's packages once (with your environment active):

```bash
git pull
conda env update -f environment.yml --prune    # or, in a venv: pip install -e .
python -c "import cnn_model, metadata_model, fusion; print('ok')"
```

Imports are unchanged (`from cnn_model.data import CLASSES`). Scripts now run as
`python src/scripts/<name>.py`.

## 2. Files you need from Aadhitya

These files are too big for git, so they're shared as `cnn_results.zip` through a link.
Unzip it **from the repo root** (`unzip cnn_results.zip`) so the files land at these paths:

| File(s) | Size | Who needs it |
|---|---|---|
| `results/cnn/fold{0-4}_outputs.npz` + `results/cnn/oof_predictions.csv` | ~35 MB | **Fusion.** CNN probabilities and embeddings for every image |
| `models/cnn_resnet50_fold0.pt` | 45 MB | Anyone running `project.ipynb` |

You also need the dataset itself (`data/raw/metadata.csv` and images). Follow "Get the data"
in the README.

## 3. Shared conventions (needed so the stages can be combined)

- **Class order:** everywhere it is `ACK, BCC, MEL, NEV, SCC, SEK`, available as
  `from cnn_model.data import CLASSES`. Probability columns must follow this order.
- **Folds:** use `data/splits/folds.csv` and never regenerate it.
- **Use the same validation split as the CNN.** For each test fold `k`:

  ```python
  from cnn_model.data import get_fold_split
  train_df, val_df, test_df = get_fold_split(k)   # patient-grouped; same split the CNN used
  meta = pd.read_csv("data/raw/metadata.csv")
  train = train_df[["img_id", "label"]].merge(meta, on="img_id")   # etc. for val/test
  ```

  Fusion depends on this. The CNN's outputs are only unbiased on `val` and `test` rows, so
  the metadata model's `val` rows must be exactly the same images.
- **Metrics:** use `from cnn_model.train import compute_metrics` (`compute_metrics(y_true,
  probs)` gives balanced accuracy, macro F1, per-class recall, and cancer
  sensitivity/specificity), so every stage reports the same numbers.
- **Don't use `biopsed`, `patient_id`, `lesion_id` or `img_id` as features.**

## 4. What's left to build

### Metadata models (stage 2) → `src/metadata_model/`
- LogReg, SVM and Random Forest on the 21 clinical features. Tune on `val_df`, keep the best
  model, and report test metrics per fold and pooled.
- Handle blanks and `UNK` values (impute, plus a "missing" indicator), and one-hot encode the
  categorical features.
- **Save outputs in the same shape as the CNN's**, so fusion can just join them:
  `results/metadata/fold{k}_outputs.npz` with `img_id`, `split` (`train`/`val`/`test`) and
  `probs` [N, 6], plus a pooled `results/metadata/oof_predictions.csv` (`img_id`,
  `prob_ACK` ... `prob_SEK`, `pred`).

### Fusion (stage 3) → `src/fusion/`
For each test fold `k`, load `results/cnn/fold{k}_outputs.npz` and the metadata outputs,
and join them on `img_id`.

- **Late fusion, averaging:** average the CNN and metadata probabilities and score on the
  `test` rows. No fitting is needed.
- **Late fusion, stacking:** a Logistic Regression on the concatenated 12 probabilities.
  **Fit it on the `val` rows** and score it on the `test` rows.
- **Intermediate fusion:** a Logistic Regression on the CNN embedding (2048-d, optionally
  reduced with PCA) plus selected metadata features. **Fit it on the `val` rows** and score
  it on the `test` rows.
- Why not fit on `train` rows: the CNN trained on those images, so its probabilities and
  embeddings there are overconfident, and a fusion model fit on them learns to over-trust the
  CNN. `val` only has ~368 images per fold, so keep the fusion models simple and strongly
  regularized.
- The number to beat is the CNN alone: **0.616 balanced accuracy** (out-of-fold). The most
  interesting thing to check is whether **SCC recall** improves; it's 0.31 for the CNN alone.

### Notebook and submission (everyone)
- Fill in sections 2 (metadata) and 3 (fusion) of `project.ipynb`, after the CNN section.
  Load saved models and results; don't train inside it. The **whole notebook must run in
  under 1 minute.**
- Sample data budget: `data/sample/` is 1.3 MB of the 5 MB limit. For metadata, add the
  rows for the 60 sample images (`data/sample/sample_images.csv` has their `img_id`s), for
  example as `data/sample/sample_metadata.csv`.
- After editing, re-run the notebook and regenerate the HTML (it must show all outputs):

  ```bash
  jupyter nbconvert --to notebook --execute --inplace project.ipynb
  jupyter nbconvert --to html project.ipynb
  ```

- Submission zip layout:

  ```
  project/
  ├── project.ipynb
  ├── project.html
  ├── data/sample/        # <= 5 MB total
  ├── models/             # trained weights the notebook loads
  └── src/                # all code
  ```

## 5. CNN results, for reference

| Balanced acc | Macro F1 | Cancer sens. | Cancer spec. |
|---|---|---|---|
| 0.616 | 0.578 | 0.812 | 0.800 |

| Recall | ACK | BCC | MEL | NEV | SCC | SEK |
|---|---|---|---|---|---|---|
| | 0.69 | 0.66 | 0.63 | 0.71 | **0.31** | 0.69 |

The main failure is SCC being confused with BCC and ACK. See `project.html` for examples and
confusion matrices.
