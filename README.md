# More Than Skin Deep: Multimodal Fusion for Skin Cancer Detection

CS 184A project. Using the PAD-UFES-20 dataset, we compare an image-only CNN, a
metadata-only classifier, and two ways of fusing them (intermediate and late) to
measure how much patient context improves skin lesion diagnosis.

Team: Aadhitya Menon, Inaya Nayaz, Jason Huffstutter

## Approach

1. **CNN (image only):** a fine-tuned, ImageNet-pretrained ResNet-50 that classifies the six lesion types.
2. **Metadata only:** Logistic Regression, SVM and Random Forest on 8 clinical features; the best
   one on validation (the SVM) is kept.
3. **Fusion:**
   - *Intermediate:* CNN embedding + selected metadata features, one Logistic Regression.
   - *Late:* average the two models' class probabilities, or stack them with a Logistic Regression.

Every model uses the same patient-grouped, diagnosis-stratified 5-fold cross-validation, with a
validation split inside the training folds for all tuning. Metrics: balanced accuracy, macro F1,
per-class recall, confusion matrices, and cancer vs. non-cancer sensitivity / specificity.

### Results so far

Out-of-fold over all 2,298 images (each image scored by the fold model that never trained on it):

| Model | Balanced acc | Macro F1 | Cancer sens. / spec. | SCC recall |
|---|---|---|---|---|
| CNN (images) | 0.616 | 0.578 | 0.812 / 0.800 | 0.31 |
| Metadata (SVM) | 0.630 | 0.555 | 0.767 / 0.859 | 0.35 |
| Fusion | *to do* | | | |

Chance balanced accuracy is about 0.17. Details are under each stage below.

## Repository layout

```
.
├── project.ipynb      # final demo notebook (runs in < 1 min on data/sample + models/)
├── project.html       # the same notebook with outputs, viewable without running anything
├── src/               # ALL code (required by the course submission)
│   ├── cnn_model/     # stage 1: image-only CNN; also the shared splits and metrics
│   ├── metadata_model/# stage 2: LogReg / SVM / RF on clinical metadata
│   ├── fusion/        # stage 3: intermediate and late fusion
│   ├── common/        # (empty) for code shared by several stages
│   └── scripts/       # prepare_data.py, make_splits.py, preprocess_images.py, make_sample_data.py
├── notebooks/         # metadata walkthroughs; exploration and experiment notebooks
├── models/            # trained models project.ipynb loads (gitignored, shared separately)
├── data/              # dataset lives here (contents gitignored); see "Get the data"
│   ├── splits/folds.csv  # the shared 5-fold split (committed)
│   └── sample/        # 60 images + CNN results for project.ipynb (committed)
├── results/           # model outputs, predictions, figures (contents gitignored)
├── environment.yml    # conda environment: all dependencies live here
└── pyproject.toml     # makes the src/ folders importable (pip install -e .)
```

## Setup

All dependencies are supported on Windows, macOS (Intel and Apple Silicon), and Linux.

### 1. Create the environment

Install Miniconda if you don't have conda, then from the repo root:

```bash
conda env create -f environment.yml
conda activate skinfusion
```

On Windows, run these in the **Anaconda Prompt** (or run `conda init powershell` once so they
work in PowerShell). Always `conda activate skinfusion` first; running the environment's
`python.exe` directly without activating can fail to load scipy's libraries on Windows.

The environment also installs this repo in editable mode, so `from cnn_model.data import CLASSES`
works from any script or notebook. Check it:

```bash
python -c "import cnn_model, metadata_model, fusion; print('ok')"
```

If that fails, or someone has added a dependency to `environment.yml`, update from the repo root:

```bash
conda env update -f environment.yml --prune
```

### 2. Strip notebook outputs on commit (once per clone)

```bash
nbstripout --install
```

### 3. Get the data

The dataset is **not** stored in git; each person downloads it once.

- Source: [PAD-UFES-20 on Mendeley Data](https://data.mendeley.com/datasets/zr7vgbcyr2/1)
- Contents: 2,298 smartphone images (`.png`) of 1,641 lesions from 1,373 patients, plus `metadata.csv`

1. Open the Mendeley link and click **Download All**. You get one zip containing
   `metadata.csv` and the images (the images are themselves split into zip parts).
2. From the repo root, with the environment active, run:

   ```bash
   python src/scripts/prepare_data.py path/to/the/downloaded.zip
   ```

Resulting layout:

```
data/
├── raw/
│   ├── metadata.csv
│   └── images/        # PAT_<patient>_<lesion>_<n>.png
└── processed/         # resized image cache, filled by preprocess_images.py (CNN training only)
```

`metadata.csv` columns (the misspellings `fitspatrick` and `biopsed` are the dataset's own):

```
patient_id, lesion_id, smoke, drink, background_father, background_mother, age,
pesticide, gender, skin_cancer_history, cancer_history, has_piped_water,
has_sewage_system, fitspatrick, region, diameter_1, diameter_2, diagnostic, itch,
grew, hurt, changed, bleed, elevation, img_id, biopsed
```

- Label: `diagnostic` in {ACK, BCC, MEL, NEV, SCC, SEK}. Cancers: BCC, MEL, SCC.
- Not features: `patient_id`, `lesion_id`, `img_id` (used to link rows), `biopsed` (gives away the label).
- `img_id` is the image file name, which is how images link to metadata rows.

### 4. GPU (CUDA), only for training the CNN

The default PyTorch install is CPU-only on Windows/Linux; Apple Silicon Macs get GPU acceleration
(MPS) automatically. Nothing except CNN training needs a GPU. With an NVIDIA GPU, reinstall PyTorch:

```bash
pip install --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu124
python -c "import torch; print('CUDA:', torch.cuda.is_available(), '| MPS:', torch.backends.mps.is_available())"
```

### What you need for each part

| To work on | You need |
|---|---|
| `project.ipynb` (demo) | Steps 1-2, plus `models/` from the team (not in git) |
| Metadata (stage 2) | Steps 1-3 |
| Fusion (stage 3) | Steps 1-3, plus the CNN outputs `results/cnn/fold{k}_outputs.npz` (`cnn_results.zip` from Aadhitya, unzipped at the repo root) and the metadata outputs (`notebooks/metadata_2_models.ipynb` makes them in about 3 min) |
| Retraining the CNN | Steps 1-4, then `python src/scripts/preprocess_images.py` |

## Shared conventions

These keep the three stages comparable and let fusion join their outputs.

- **Folds:** `data/splits/folds.csv` (committed) puts every image in one of 5 folds (`fold` = 0 to 4),
  grouped by patient (no patient in two folds) and stratified by diagnosis. Never regenerate it: it
  was made once by `python src/scripts/make_splits.py` (fixed seed), which refuses to overwrite it
  without `--force`, and changing it invalidates every result.
- **Train / val / test for fold `k`:** always use the same split:

  ```python
  from cnn_model.data import get_fold_split
  train_df, val_df, test_df = get_fold_split(k)   # test = fold k; train/val = the rest, by patient
  ```

  `val` (about 20% of the other folds) is for all tuning; `test` is for final scoring only.
- **Class order:** `ACK, BCC, MEL, NEV, SCC, SEK` everywhere (`cnn_model.data.CLASSES`). Probability
  columns follow this order.
- **Metrics:** `from cnn_model.train import compute_metrics`; `compute_metrics(y_true, probs)` gives
  balanced accuracy, macro F1, per-class recall and cancer sensitivity / specificity.
- **Outputs per stage** (`results/<stage>/`): `fold{k}_outputs.npz` with `img_id`, `split`
  (`train` / `val` / `test`) and `probs` [N, 6] for every image from fold `k`'s model, plus a pooled
  `oof_predictions.csv` (`img_id`, `prob_ACK` ... `prob_SEK`, `pred`).

## Stage 1: CNN (image only)

An ImageNet-pretrained **ResNet-50** whose final layer is replaced by a new 6-class head
(dropout 0.3, then a linear layer). The whole network is fine-tuned. Code is in `src/cnn_model/`.
The CNN only needs `data/raw/images/` and `data/splits/folds.csv` (which has the labels), not
`metadata.csv`.

### Reproduce from scratch

```bash
python src/scripts/preprocess_images.py      # resize once -> data/processed/images_256/ (~10 s)
python -m cnn_model.train                    # all 5 folds, ~1 h on an Apple-silicon GPU
python -m cnn_model.run_experiments          # optional: fold-0 tuning experiments (~1.5 h)
python src/scripts/make_sample_data.py       # 60 sample images for project.ipynb
cp results/cnn/fold0_weights.pt models/cnn_resnet50_fold0.pt
```

On a Mac, prefix long runs with `caffeinate -i` so the Mac doesn't sleep partway through.
Quick smoke test: `python -m cnn_model.train --folds 0 --epochs 2 --limit 128`.

Training details (`src/cnn_model/train.py`): random 224 px crops, flips, ±30° rotation and
color jitter; AdamW (learning rate 1e-4 for the backbone, 1e-3 for the head) with 1 epoch of warmup
and cosine decay; class-weighted cross-entropy with 0.05 label smoothing; early stopping on
validation balanced accuracy (at most 25 epochs, patience 7).

### Outputs (`results/cnn/`, gitignored)

| File | Contents |
|---|---|
| `oof_predictions.csv` | One row per image: its 6 class probabilities from the fold model that never trained on it (`prob_ACK` ... `prob_SEK`), plus `pred` |
| `fold{k}_outputs.npz` | For **every** image, from fold `k`'s model: `img_id`, `split` (`train`/`val`/`test`), `label`, `probs` [N, 6], `embeddings` [N, 2048] (float16) |
| `fold{k}_weights.pt` | Best weights for fold `k` (float16, 45 MB) |
| `fold{k}_history.csv`, `metrics.json`, `train.log` | Per-epoch curves and test metrics |

### Results

| Metric | Score |
|---|---|
| Balanced accuracy | **0.616** |
| Macro F1 | 0.578 |
| Accuracy | 0.648 |
| Cancer sensitivity / specificity | 0.812 / 0.800 |
| Test balanced accuracy per fold | 0.597 to 0.635 |

| Recall | ACK | BCC | MEL | NEV | SCC | SEK |
|---|---|---|---|---|---|---|
| | 0.69 | 0.66 | 0.63 | 0.71 | **0.31** | 0.69 |

- **SCC is the weak spot:** 42% of SCCs are predicted as BCC and 19% as ACK, and 16% of BCCs
  are predicted as SCC. These classes look alike in smartphone photos, so this is where
  metadata should help most.
- MEL's errors are mostly NEV (23%), which means some melanomas are mistaken for moles.
- Tuning on fold 0's validation set (never the test fold): flip test-time augmentation (0.648),
  float16 mixed precision (0.659), a class-balanced sampler instead of a weighted loss (0.610), and
  320 px images (0.630) all failed to beat the baseline (0.662), so the baseline is the final model.
  See `results/cnn_experiments/summary.csv`.

## Stage 2: Metadata only

Logistic Regression, an SVM and a Random Forest on 8 clinical features; the best one on validation
is kept. The work is in two notebooks, backed by code in `src/metadata_model/`:

| Notebook | What it does |
|---|---|
| `notebooks/metadata_1_preprocessing.ipynb` | Explores the raw columns, shows why 13 of them are dropped, and shows the encoding |
| `notebooks/metadata_2_models.ipynb` | Tunes all three models on the 5 folds (about 3 min), compares them, and exports the chosen one |

`src/metadata_model/data.py` holds the cleaning and preprocessing; `train.py` holds the model grids,
the CV loop and the export (`python -m metadata_model.train` reruns everything without the notebook).

- **Features:** `age`, `region` and six symptom answers (`itch`, `grew`, `hurt`, `changed`, `bleed`,
  `elevation`). The other 13 clinical columns are dropped: they are blank in the same 804 rows and
  none of those rows is a cancer, because the blanks follow the biopsy protocol. A blank would
  effectively give away the label, just like `biopsed`.
- **Preprocessing** (fit on train rows only): `age` standardized, the rest one-hot encoded.
  All models use balanced class weights.
- **Tuning:** each family's grid is fit on `train` and scored on `val` (balanced accuracy).
  The kept model is fit on `train` only, so its `val` probabilities are unbiased for fusion.
  The SVM's scores are turned into probabilities with sigmoid calibration.
- **Choice:** the family with the best mean **validation** balanced accuracy over the 5 folds, the
  SVM. It is fixed as `FINAL_MODEL = "svm"` in `train.py`; the notebook warns if a rerun disagrees.

### Outputs (`results/metadata/`, gitignored)

The same format as the CNN's: `fold{k}_outputs.npz` (`img_id`, `split`, `label`, `probs` [N, 6]) and
`oof_predictions.csv`, plus `fold{k}_model.joblib`, `model_comparison.csv`, `feature_importance.csv`
(permutation importance on `val` rows) and `metrics.json`. Fold 0's model is copied to
`models/metadata_svm_fold0.joblib`; load it with `metadata_model.train.FINAL_MODEL_PATH` rather than
repeating the path.

### Results

Mean (std) over the 5 folds:

| Model | Val balanced acc | Test balanced acc | Test macro F1 |
|---|---|---|---|
| Logistic Regression | 0.699 (0.044) | 0.649 (0.028) | 0.571 (0.034) |
| **SVM (RBF), chosen** | **0.703** (0.021) | 0.630 (0.046) | 0.557 (0.042) |
| Random Forest | 0.679 (0.019) | 0.623 (0.034) | 0.552 (0.036) |

Chosen SVM, pooled out-of-fold: balanced accuracy 0.630, macro F1 0.555, cancer
sensitivity / specificity 0.767 / 0.859.

| Recall | ACK | BCC | MEL | NEV | SCC | SEK |
|---|---|---|---|---|---|---|
| | 0.70 | 0.58 | 0.71 | 0.79 | 0.35 | 0.64 |

- Most important features: age, `changed`, region, then `itch`, `elevation`, `bleed`.
- Overall about as good as the CNN, but with different mistakes (better on MEL and NEV, worse on
  BCC and SEK), which is what fusion can exploit.
- **Caveat:** about 350 of the roughly 400 `UNK` answers in `grew` / `changed` are cancers, so part
  of this score may come from how the data was recorded. See `metadata_1_preprocessing.ipynb`.

## Stage 3: Fusion (to do)

Code goes in `src/fusion/`. For each test fold `k`, join `results/cnn/fold{k}_outputs.npz` and
`results/metadata/fold{k}_outputs.npz` on `img_id`:

- **Late fusion, averaging:** average the two models' probabilities; score on the `test` rows.
- **Late fusion, stacking:** a Logistic Regression on the 12 concatenated probabilities.
- **Intermediate fusion:** a Logistic Regression on the CNN embedding (2048-d, optionally reduced
  with PCA) plus the metadata features.

**Fit fusion models on the `val` rows and score them on the `test` rows.** The CNN trained on the
`train` rows, so its probabilities and embeddings there are overconfident, and a model fit on them
learns to over-trust the CNN. `val` has only about 368 images per fold, so keep the fusion models
simple and strongly regularized. The number to beat is the better single model, and the most
interesting check is whether SCC recall improves.

## Demo notebook and submission

`project.ipynb` loads saved models and results (it never trains) and must run in **under 1 minute**.
To view it without running anything, open `project.html`. To run it, put the files from `models/`
(`cnn_resnet50_fold0.pt` from Aadhitya, `metadata_svm_fold0.joblib` from the metadata notebook) in
place, then `jupyter lab project.ipynb` and Run All Cells.

After editing it, re-run it and regenerate the HTML (it must show all outputs):

```bash
jupyter nbconvert --to notebook --execute --inplace project.ipynb
jupyter nbconvert --to html project.ipynb
```

Submission zip layout (`data/sample/` must stay under 5 MB; it is about 1.3 MB now):

```
project/
├── project.ipynb
├── project.html
├── data/sample/
├── models/
└── src/
```
