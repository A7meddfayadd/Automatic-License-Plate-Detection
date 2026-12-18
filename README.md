# PlateFinder - Car License Plate Localization (CSE281)

[![tests](https://github.com/A7meddfayadd/Automatic-License-Plate-Detection/actions/workflows/tests.yml/badge.svg)](https://github.com/A7meddfayadd/Automatic-License-Plate-Detection/actions/workflows/tests.yml)

Classical image-processing pipeline that locates the license plate in a photo
of a car. Course project for **CSE281 Digital Image Processing**, Weeks 9-14.

**Status:** Week 12 pipeline implementation is available on the review branch.
All three pipelines run on the development split. Week 13 tuning, ablations,
the one-time held-out test evaluation, and the final report remain.

## Problem statement

A traffic-monitoring technician receives photos from fixed or handheld cameras
and needs the license-plate region isolated before a human reads the plate.
The pipeline takes one raw photo and returns the plate bounding box (or
several boxes when a scene contains more than one car) together with the plate
count. A missed plate forces a reviewer to inspect the whole image; a false box
wastes review time and may crop a sensitive region. The **primary metric is
per-image bounding-box IoU** against the best reference box, summarized as
mean +/- standard deviation and hit rate at IoU >= 0.5. IoU grades both
position and size errors continuously, matches the cost of cropping the wrong
region, and is the standard localization measure. **Absolute count error** is
the secondary metric because 23 unique scenes contain 2-6 plates.

- **Input:** RGB `uint8` 0-255 at native resolution (225-600 x 141-531 px);
  grayscale `uint8` for the Week-10 baselines.
- **Output:** `x1, y1, x2, y2` plate box in native pixels, plus plate count.
- **Scope:** classical processing only (no learned models), NumPy + OpenCV +
  scikit-image + SciPy + Matplotlib, runnable on free Colab CPU.

## Dataset

**Car License Plate Detection** - 433 real street/car photos with 471
reference boxes, **CC0 1.0**.

- Kaggle: <https://www.kaggle.com/datasets/andrewmvd/car-plate-detection>
- DatasetNinja conversion: <https://datasetninja.com/car-license-plate-detection>
- Local preparation: `python data/get_dataset.py --archive <archive>`

Verified content and the duplicate/label-quality analysis are in
[data/README.md](data/README.md). The archive is not committed.

### Dataset criteria check

| Criterion | Requirement | Evidence | Status |
|---|---|---|---|
| Size | >= 100 real images | 299 unique scenes (433 files) | Met |
| Ground truth | reference answer for every image | 471 boxes, every image annotated | Met |
| Task difficulty | needs object/background separation | box localization, 23 multi-plate scenes | Met |
| Real-world mess | >= 2 of low contrast / uneven light / noise / blur | contrast p05 47.4; noise sigma p95 21.4; illumination range p95 244; blur p05 341 | Met |
| Licence | academic use | CC0 1.0 | Met |
| Feasibility | < 10 min on free Colab CPU | baselines: 209 scenes in a few seconds | Met |
| Not a toy | no sample/synthetic data, not one filter | 299 real photos; both baselines fail (IoU about 0.05) | Met |

### Data-quality finding

The 433 files collapse to **299 unique scenes** (85 duplicate groups, 219
files). Copies carry slightly different boxes: matched-box IoU median 0.825,
10th percentile 0.671, 3.4 % below 0.5. The split therefore operates on
duplicate groups, one canonical copy per group is evaluated, and 134 redundant
files are excluded. This imposes a label-noise ceiling of about 0.17 IoU on any
detector and is reported with the results.

## Week 9-10 results

### Split

| Set | Unique scenes | Purpose |
|---|---:|---|
| Development | 209 | all tuning and baseline measurement |
| Test | 90 | untouched until Week 13 |

Frozen in `data/splits/dev_test.json`, seed 42. No duplicate group straddles
the two sets.

### Controlled degradation

`src/data.py` generates degraded copies with a fixed seed for four known noise
models: Gaussian, salt-and-pepper, speckle and Poisson, each at a chosen level.
`tests/test_data.py` checks the level of every model. These copies are the
input to the restoration and robustness experiments in Weeks 11-12.

### Baselines on the development set

Both baselines follow the specification: threshold raw grayscale intensity,
keep the largest connected component, and score its box. Full per-image rows
are in `experiments/baselines_dev.csv`.

| Pipeline | Mean IoU | Std IoU | Median IoU | Hit@0.5 | Mean count error | ms/image |
|---|---:|---:|---:|---:|---:|---:|
| Trivial: fixed threshold 127 | 0.0579 | 0.1606 | 0.0115 | 0.033 | 0.105 | 1.54 |
| Simple: Otsu + 3x3 opening | 0.0523 | 0.1470 | 0.0100 | 0.029 | 0.105 | 1.05 |

Best cases: `Cars109.png` (0.968, trivial), `Cars37.png` (0.950, simple).
Worst cases: `Cars107.png` and `Cars100.png` (0.000) where the largest bright
component is the sky, road or car body. This is an honest baseline failure and
motivates the gradient-based Pipeline A.

Example outputs: `experiments/figures/week10_baselines.png`.
Summary: `experiments/baselines_dev_results.md`.
Experiment log: `experiments/experiment_log.csv`.

### Image analysis (Week 10)

Executed notebook: `notebooks/01_image_analysis.ipynb` (outputs included).

| Question | Finding | Design decision |
|---|---|---|
| Image formats | 315 RGBA uint16, 110 RGB uint8, 8 RGBA uint8 | one loader: 16->8 bit, drop alpha, RGB/grayscale |
| Plate scale | median 69 x 25 px, width p25/p75 38/114 px | multi-scale candidates, area/aspect filtering |
| Contrast tail | gray std p05 = 47.4 | test gamma and CLAHE before edges |
| Illumination | smoothed block range p95 = 244 | background correction / adaptive threshold |
| Noise | residual sigma p95 = 21.4 | compare mean, Gaussian, median under controlled noise |
| Spectra | strong horizontal/vertical background energy | direction-specific Sobel/LoG, wide horizontal closing |
| Resolution | lowest passing scale 0.75 | never downscale below 0.75 |
| Gray levels | lowest passing count 4 | keep >= 4 levels |
| Baselines | mean IoU about 0.05 | start Pipeline A from gradients + morphology |
| Duplicates | 299 scenes, label jitter median 0.825 | group split, canonical copy, report label noise |

Figures are in `experiments/figures/`; conclusions and decisions are also
saved in `experiments/week10_findings.md`.

## Repository layout

```
configs/baselines.yaml          Week-10 baseline configuration
data/get_dataset.py             extract and validate the dataset
data/README.md                  source, licence, duplicate audit
data/splits/dev_test.json       frozen duplicate-aware split
notebooks/01_image_analysis.ipynb   executed Week-10 analysis
notebooks/02_week12_pipelines.ipynb Colab-ready Week-12 pipeline run
src/data.py                     loader, boxes, split, controlled degradation
src/metrics.py                  MSE, PSNR, mask/box IoU, count error
src/enhancement.py              histograms, point transforms, smoothing
src/restoration.py              spatial restoration filters
src/frequency.py                DFT and frequency-domain filters
src/segmentation.py             edge responses and thresholding
src/morphology.py               morphology and plate candidates
src/pipeline.py                 two baselines and Pipelines A/B/C
src/evaluate.py                 dev evaluation, log, figure
tests/test_data.py              controlled-degradation checks
tests/test_enhancement.py       hand-worked and OpenCV-matched checks
tests/test_metrics.py           hand-worked metric checks
experiments/                    log, per-image CSV, summary, findings, figures
docs/checkpoint_w9_w10.md       evidence for both checkpoints
app/                            demo app (Weeks 13-14)
report/                         report PDF and slides (Weeks 13-14)
```

Weeks 11-12 add `restoration.py`, `frequency.py`, `segmentation.py`,
`morphology.py`, `run_restoration_experiments.py` and Pipelines A/B/C are now
under the project package and have a single development-set run path.

## Setup and commands

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python data/get_dataset.py --archive /path/to/car-license-plate-DatasetNinja.tar
python -m unittest discover -s tests -v
python -m src.evaluate
python run_restoration_experiments.py
python -m nbconvert --to notebook --execute --inplace notebooks/01_image_analysis.ipynb
```

On Colab, clone/upload the repository and dataset, run the same commands, and
skip installing OpenCV if it is already present. Pinned versions are in
`requirements.txt`; the local verification used
`opencv-python-headless==4.10.0.84` (same `cv2` API, no GUI).

Reproducibility: one seed (42), one frozen split file, and one command per
result. `python -m src.evaluate` compares both baselines and Pipelines A/B/C
on the development split under clean, Gaussian, and salt-and-pepper inputs.
`python run_restoration_experiments.py` runs restoration on development images.
Neither command reads test images.

## Team roles 

Teams of six; for teams of five, merge the Tech Lead and Data/Baseline roles.

| # | Role | Name | Work package (Weeks 9-10) |
|---|---|---|---|
| 1  | Tech Lead | ahmed | problem framing, repository, config, integration, review |
| 2  | Data & Baseline Engineer | jooks | loader, duplicate audit, split, metrics, both baselines |
| 3  | Enhancement Engineer | haneen | histograms, contrast, resolution/gray-level study |
| 4  | Restoration & Frequency Engineer | judy | noise model analysis, spectra, illumination study |
| 5  | Segmentation Engineer | malak | criteria audit, baseline/threshold review |
| 6  | Morphology & Evaluation Engineer | habiba | failure-case review, evaluation plan, later demo |

Every member still owes at least two NumPy implementations and one experiment,
as required by the specification.

### Contribution table template (report)

| Member | Work package | Files | Experiments run |
|---|---|---|---|
| ahmed | Tech Lead | README, configs, review | split/baseline reproduction |
| jooks | Data & Baseline | data.py, metrics.py, evaluate.py, tests | baseline dev run |
| haneen | Enhancement | enhancement.py, enhancement_study.py, enhancement_ablation.py, tests | smoothing kernel-size study, point transformations, enhancement ablation, sharpening comparison |
| judy | Restoration & Frequency | notebook sections 4-6 | noise/spectrum study |
| malak | Segmentation | analysis review | criteria audit |
| habiba | Morphology & Evaluation | evaluation review | baseline failure review |

## Roadmap

- **Week 9 - done:** topic and dataset settled, metric fixed, roles assigned,
  repository and config created.
- **Week 10 - done:** image analysis frozen, dev/test split with ground truth,
  metric functions tested by hand, both baselines measured, controlled
  degradation available.
- **Weeks 11-12 - implementation checkpoint:** Pipelines A/B/C run end to
  end; hand-worked and OpenCV-matched checks are in `tests/`; the frozen
  development-set comparison and noise results are in `experiments/`.
- **Week 13:** tune on development data, finish the four ablations, freeze the
  selected pipeline, evaluate the baselines and final pipeline once on test,
  inspect at least 20 worst test cases, and draft the report.
- **Week 14:** tag `v1.0`, report PDF and slides in `report/`, live demo,
  individual defense.
