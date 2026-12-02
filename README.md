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
   - *Intermediate:* CNN embedding + metadata features, one Logistic Regression.
   - *Late:* average the two models' class probabilities, or stack them with a Logistic Regression.

Every model uses the same patient-grouped, diagnosis-stratified 5-fold cross-validation, with a
validation split inside the training folds for all tuning. Metrics: balanced accuracy, macro F1,
per-class recall, confusion matrices, and cancer vs. non-cancer sensitivity / specificity.

### Results

Out-of-fold over all 2,298 images (each image scored by the fold model that never trained on it):

| Model | Balanced acc | Macro F1 | Cancer sens. / spec. | SCC recall |
|---|---|---|---|---|
| CNN (images) | 0.616 | 0.578 | 0.812 / 0.800 | 0.31 |
| Metadata (SVM) | 0.630 | 0.555 | 0.767 / 0.859 | 0.35 |
| Late fusion, equal average | 0.699 | 0.642 | 0.864 / 0.876 | 0.35 |
| Late fusion, stacking | 0.699 | **0.660** | 0.855 / 0.893 | **0.41** |
| Intermediate fusion | 0.681 | 0.641 | 0.822 / 0.902 | 0.33 |

Chance balanced accuracy is about 0.17. Fusion beats the better single model by about 7 points
(late stacking vs metadata: +0.069, 95% patient-bootstrap CI +0.036 to +0.103) and wins on every
test fold. The fusion methods are statistically tied with each other on balanced accuracy.

### Where the details are

| Stage | Notebook | Code |
|---|---|---|
| Overview and demo (all three stages) | `project.ipynb` (or `project.html`, no running needed) | |
| 1. CNN | `project.ipynb`, section 1 | `src/cnn_model/` |
| 2. Metadata | `project.ipynb`, section 2; evidence in `notebooks/metadata.ipynb` | `src/metadata_model/` |
| 3. Fusion | `project.ipynb`, section 3; extra checks in `notebooks/fusion.ipynb` | `src/fusion/` |

## Repository layout

```
.
├── project.ipynb      # final demo notebook (runs in < 1 min on data/sample + models/)
├── project.html       # the same notebook with outputs, viewable without running anything
├── src/               # ALL code (required by the course submission)
│   ├── cnn_model/     # stage 1: image-only CNN; also the shared splits and metrics
│   ├── metadata_model/# stage 2: LogReg / SVM / RF on clinical metadata
│   ├── fusion/        # stage 3: intermediate and late fusion, bootstrap CIs
│   └── scripts/       # data prep, splits, image cache, sample data and sample results export
├── notebooks/         # the evidence behind the metadata and fusion choices
├── models/            # trained models project.ipynb loads (gitignored, shared separately)
├── data/              # dataset lives here (contents gitignored); see "Get the data"
│   ├── splits/folds.csv  # the shared 5-fold split (committed)
│   └── sample/        # 60 images, their metadata, and every stage's predictions for project.ipynb (committed)
├── results/           # each stage's outputs and predictions (contents gitignored)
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

scikit-learn is pinned to the exact version the `models/*.joblib` files were saved with; loading
them with a different version can warn or fail.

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
2. Put that zip in `data/raw/`, then from the repo root, with the environment active, run:

   ```bash
   python src/scripts/prepare_data.py
   ```

Resulting layout:

```
data/
├── raw/
│   ├── metadata.csv
│   └── images/        # PAT_<patient>_<lesion>_<n>.png
└── processed/         # resized image cache, filled by preprocess_images.py (CNN training only)
```

- Label: `diagnostic` in {ACK, BCC, MEL, NEV, SCC, SEK}. Cancers: BCC, MEL, SCC.
- Not features: `patient_id`, `lesion_id`, `img_id` (used to link rows), `biopsed` (gives away the label).
- `img_id` is the image file name, which is how images link to metadata rows.
- The misspellings `fitspatrick` and `biopsed` are the dataset's own column names.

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
| Fusion (stage 3) | Steps 1-3, plus the CNN outputs `results/cnn/fold{k}_outputs.npz` (`cnn_results.zip` from Aadhitya, unzipped at the repo root) and the metadata outputs (`python -m metadata_model.train` makes them in about 3 min) |
| Retraining the CNN | Steps 1-4 |

## Shared conventions

These keep the three stages comparable and let fusion join their outputs.

- **Folds:** `data/splits/folds.csv` (committed) puts every image in one of 5 folds (`fold` = 0 to 4),
  grouped by patient (no patient in two folds) and stratified by diagnosis. Never regenerate it: it
  was made once by `python src/scripts/make_splits.py` (fixed seed), which refuses to overwrite it,
  and changing it invalidates every result.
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
- **Outputs per stage** (`results/<stage>/`, gitignored). These pass data between stages; the
  notebooks are where results are explained.
  - `fold{k}_outputs.npz` (CNN and metadata): `img_id`, `split` (`train` / `val` / `test`), `label`
    and `probs` [N, 6] for every image from fold `k`'s model (the CNN's also has `embeddings`
    [N, 2048]). This is fusion's input.
  - `oof_predictions.csv` (every stage): each image's prediction from the fold model that never
    trained on it (`prob_ACK` ... `prob_SEK` and `pred`; fusion has one predicted-class column per
    method). `project.ipynb` computes all its tables from copies of these in `data/sample/`.

## Reproduce from scratch

These commands make every file in `results/`, `models/` and `data/sample/`. The notebooks only
explain the choices; they don't produce anything the other stages need.

```bash
# Stage 1: CNN (needs the images; ~1 h on an Apple-silicon GPU)
python src/scripts/preprocess_images.py      # resize once -> data/processed/images_256/
python -m cnn_model.train                    # all 5 folds
python src/scripts/make_sample_data.py       # 60 sample images for project.ipynb
cp results/cnn/fold0_weights.pt models/cnn_resnet50_fold0.pt

# Stage 2: metadata (~3 min on a laptop CPU; also writes models/metadata_svm_fold0.joblib)
python -m metadata_model.train

# Stage 3: fusion (~2 min on a laptop CPU; needs results/cnn/ and results/metadata/,
# also writes models/fusion_fold0.joblib)
python -m fusion.train

# Copy the predictions project.ipynb uses into data/sample/ (rerun after retraining any stage)
python src/scripts/export_sample_results.py
```

The scripts take no command-line options; settings such as the number of epochs are constants at
the top of each file. On a Mac, prefix long runs with `caffeinate -i`.

## Demo notebook and submission

`project.ipynb` loads saved models and results (it never trains) and must run in **under 1 minute**.
To view it without running anything, open `project.html`. To run it, put the three files in
`models/` (`cnn_resnet50_fold0.pt`, `metadata_svm_fold0.joblib`, `fusion_fold0.joblib`, about
48 MB together), then `jupyter lab project.ipynb` and Run All Cells. It reads everything else
from `data/sample/`.

After editing it, re-run it and regenerate the HTML (it must show all outputs):

```bash
jupyter nbconvert --to notebook --execute --inplace project.ipynb
jupyter nbconvert --to html project.ipynb
```

Submission zip layout (`data/sample/` must stay under 5 MB; it is about 1.8 MB now):

```
project/
├── project.ipynb
├── project.html
├── data/sample/
├── models/
└── src/
```
