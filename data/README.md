# Data

## Source

**Car License Plate Detection** (license plates on cars, 433 photos).

- Kaggle: <https://www.kaggle.com/datasets/andrewmvd/car-plate-detection>
- DatasetNinja conversion: <https://datasetninja.com/car-license-plate-detection>
- Licence: **CC0 1.0** (public domain dedication). See `raw/LICENSE.md`
  after extraction.

The archive is not committed. Download it and run:

```bash
python data/get_dataset.py --archive /path/to/car-license-plate-DatasetNinja.tar
```

Expected layout:

```
data/raw/
  LICENSE.md
  README.md
  meta.json
  ds/
    img/Cars0.png, Cars1.png, ...
    ann/Cars0.png.json, Cars1.png.json, ...
```

The Kaggle page ships `images/` and Pascal-VOC `annotations/*.xml`. The loader
expects the DatasetNinja conversion (`ds/img` plus Supervisely `ds/ann` JSON),
so download that archive rather than the raw Kaggle zip.

## Setup for the team

One person prepares the data and everyone reuses the same folder. The raw
archive stays out of git (`data/raw/` is in `.gitignore`).

```bash
git clone https://github.com/A7meddfayadd/Automatic-License-Plate-Detection.git
cd Automatic-License-Plate-Detection
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python data/get_dataset.py --archive /path/to/car-license-plate-DatasetNinja.tar
```

The script extracts into `data/raw` and checks the layout. It prints
`images: 433  annotations: 433` and `dataset ready` when everything is in
place. If it prints a warning, fix the data before running experiments.

Quick check from Python:

```python
from src import data
samples = data.discover_samples()
split = data.ensure_split(samples)
print(len(samples), split["n_unique_scenes"], len(split["dev"]), len(split["test"]))
# 433 299 209 90
```

`data/splits/dev_test.json` is committed, so `ensure_split` loads it instead of
building a new one. Do not delete it unless the split really has to change.

## Verified content (27 Nov 2026)

| Item | Value |
|---|---|
| Image files | 433 PNG |
| Annotation files | 433 JSON (Supervisely rectangles, class `license plate`) |
| Reference boxes | 471 |
| Images with 2 plates | 18 |
| Images with 4 plates | 5 |
| Images with 6 plates | 1 |
| Image sizes | 128 distinct sizes, 225-600 px wide, 141-531 px high |
| Pixel formats | 110 x RGB uint8, 8 x RGBA uint8, 315 x RGBA uint16 |

## Duplicate scenes and label jitter

A pixel hash of the normalised grayscale image shows **299 unique scenes**:
85 groups contain duplicate files (2-5 copies, 219 files in total). The copies
carry slightly different reference boxes; matched-box IoU between copies has
median 0.825, 10th percentile 0.671, and 3.4 % of pairs fall below 0.5.

Consequences, implemented in `src/data.py`:

1. The development/test split operates on duplicate groups, so one scene never
   appears in both sets.
2. One canonical copy (lexicographically first name) represents each group in
   evaluation; 134 duplicate copies are excluded to avoid double counting.
3. Label noise of roughly 0.17 IoU is expected even for a perfect detector and
   is discussed in the report.

The generated split is `data/splits/dev_test.json` (209 dev scenes, 90 test
scenes, seed 42). Delete it to regenerate with the same settings.

## Using the split

- Tuning, baselines and every Week-11/12 experiment use **dev only**:
  `data.get_split_samples("dev", samples=samples, split=split)`.
- The test split stays unread until Week 13. `python -m src.evaluate` never
  opens a test image.
- One canonical copy per duplicate group is evaluated. `split["duplicates"]`
  lists the redundant copies.

## Controlled degradation

The noise models live in `src/data.py` and are checked by
`tests/test_data.py`. Every function takes a 2-D grayscale or 3-D colour
`uint8` image and returns a new `uint8` image of the same shape.

| Function | Noise | Level argument | Week-11 levels |
|---|---|---|---|
| `add_gaussian_noise` | additive Gaussian | `sigma`, gray levels | 5, 10, 20 |
| `add_salt_pepper_noise` | salt and pepper | `amount`, pixel fraction | 1 %, 3 %, 5 % |
| `add_speckle_noise` | multiplicative | `sigma`, relative | not in the Week-11 table |
| `add_poisson_noise` | photon | `scale`, photons per gray level | not in the Week-11 table |

`degrade_image(image, noise_type, level, seed)` dispatches by name. A fixed
seed gives the same output every time:

```python
from src import data
gray = data.load_image("data/raw/ds/img/Cars0.png", color=False)
noisy = data.degrade_image(gray, "gaussian", 10.0, seed=42)
```

The robustness run applies the same noise seed to every pipeline, so all
pipelines see exactly the same pixels. The levels are stored in
`configs/baselines.yaml` under `degradation`.

## Evaluation outputs

```bash
python -m src.evaluate                  # clean and noise tables
python -m src.evaluate --skip-noise     # clean Week-10 tables only
```

| File | Content |
|---|---|
| `experiments/baselines_dev.csv` | per-image clean results, both baselines |
| `experiments/baselines_dev_results.md` | clean summary table |
| `experiments/robustness_dev.csv` | per-image rows for every pipeline and condition |
| `experiments/robustness_dev_results.md` | mean IoU and hit@0.5 under noise |
| `experiments/figures/week11_robustness.png` | mean IoU against noise level |
| `experiments/experiment_log.csv` | one row per run, Week 10 and Week 11 |

The robustness table fills in Pipeline A automatically once
`src/pipeline.py` exposes a callable `pipeline_a(gray)`.
