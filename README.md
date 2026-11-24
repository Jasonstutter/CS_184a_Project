# More Than Skin Deep: Multimodal Fusion for Skin Cancer Detection

CS 184A project. Using the PAD-UFES-20 dataset, we compare an image-only CNN, a
metadata-only classifier, and two ways of fusing them (intermediate and late) to
measure how much patient context improves skin lesion diagnosis.

Team: Aadhitya Menon, Inaya Nayaz, Jason Huffstutter

## Approach

1. **CNN (image only):** fine-tune an ImageNet-pretrained CNN to classify the six lesion types.
2. **Metadata only:** Logistic Regression, SVM, and Random Forest on 21 clinical features; keep the best.
3. **Fusion:**
   - *Intermediate:* CNN embedding + selected metadata features, one Logistic Regression.
   - *Late:* average the two models' class probabilities, or stack them with a Logistic Regression.

Evaluation uses 5-fold cross-validation grouped by patient and stratified by diagnosis,
with an inner validation split for all tuning. Metrics: balanced accuracy, macro F1,
per-class recall, confusion matrices, and cancer vs. non-cancer sensitivity/specificity.

## Repository layout

```
.
├── common/            # shared code: paths, CV folds, metrics
├── cnn_model/         # stage 1: image-only CNN
├── metadata_model/    # stage 2: LogReg / SVM / RF on clinical metadata
├── fusion/            # stage 3: intermediate and late fusion
├── scripts/           # prepare_data.py, make_splits.py
├── notebooks/         # exploration and experiment notebooks
├── data/              # dataset lives here (contents gitignored); see "Get the data"
├── results/           # model outputs, predictions, figures (contents gitignored)
├── environment.yml    # conda environment: all dependencies live here
└── pyproject.toml     # makes the folders importable (pip install -e .)
```

## Setup

All dependencies have official wheels for Windows, macOS (Intel and Apple Silicon), and
Linux.

### 1. Create the environment

Install Miniconda if you don't have conda, then from the repo root:

```bash
conda env create -f environment.yml
conda activate skinfusion
```

On Windows, run these in the **Anaconda Prompt** (or run `conda init powershell` once
so they work in PowerShell).

When someone adds a dependency to `environment.yml`, everyone updates with:

```bash
conda env update -f environment.yml --prune
```

### 2. GPU (CUDA), optional

The default PyTorch install is CPU-only on Windows/Linux. Apple Silicon Macs get GPU
acceleration (MPS) automatically. With an NVIDIA GPU, reinstall PyTorch using the following
command:

```bash
pip install --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

Verify:
```bash
python -c "import torch; print('CUDA:', torch.cuda.is_available(), '| MPS:', torch.backends.mps.is_available())"
```

### 3. Strip notebook outputs on commit (once per clone)

```bash
nbstripout --install
```

### 4. Get the data

The dataset is **not** stored in git; each person downloads it once.

- Source: [PAD-UFES-20 on Mendeley Data](https://data.mendeley.com/datasets/zr7vgbcyr2/1)
- Contents: 2,298 smartphone images (`.png`) of 1,641 lesions from 1,373 patients, plus `metadata.csv`

1. Open the Mendeley link and click **Download All**. You get one zip containing
   `metadata.csv` and the images (the images are themselves split into zip parts).
2. From the repo root, with the environment active, run:

   ```bash
   python scripts/prepare_data.py path/to/the/downloaded.zip
   ```

Resulting layout:

```
data/
├── raw/
│   ├── metadata.csv
│   └── images/        # PAT_<patient>_<lesion>_<n>.png
└── processed/         # cached / resized outputs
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
- Many rows have blank lifestyle / history fields, and the symptom columns contain `UNK`.

### 5. Cross-validation folds

`data/splits/folds.csv` is **already committed**, so there's nothing to run. It assigns
every image to one of 5 folds (`fold` = 0 to 4). Folds are grouped by patient, so no
patient's images appear in two folds, and stratified by diagnosis, so each fold has about
the same class mix. Every model (CNN, metadata, fusion) must use these same folds so the
results are comparable.

Using it, for each test fold `k`:

```python
import pandas as pd

folds = pd.read_csv("data/splits/folds.csv")
meta = pd.read_csv("data/raw/metadata.csv").merge(folds[["img_id", "fold"]], on="img_id")

for k in range(5):
    test = meta[meta["fold"] == k]        # final scoring only
    train = meta[meta["fold"] != k]       # carve a validation set out of this
    ...
```

Don't regenerate the file. It was created once with `python scripts/make_splits.py`
(fixed random seed), and the script refuses to overwrite it unless given `--force`.
Only do that if the whole team agrees, since it invalidates every earlier result.





