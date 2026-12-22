# PlateFinder - Car License Plate Localization (CSE281)

[![tests](https://github.com/A7meddfayadd/Automatic-License-Plate-Detection/actions/workflows/tests.yml/badge.svg)](https://github.com/A7meddfayadd/Automatic-License-Plate-Detection/actions/workflows/tests.yml)

Classical image-processing pipeline that locates the license plate in a photo
of a car. Course project for **CSE281 Digital Image Processing**, Weeks 9-14.

**Status:** final pipeline frozen in `configs/final.yaml` and scored once the tuning was
over. Report: [`report/report.pdf`](report/report.pdf). Slides:
[`report/slides/final_slides.pptx`](report/slides/final_slides.pptx). Demo video:
[`report/demo_video.mp4`](report/demo_video.mp4) (recorded on the public demo).

| Pipeline | Test IoU (90 scenes) | Test hit@0.5 | Dev IoU (209 scenes) |
|---|---:|---:|---:|
| Trivial baseline (T = 127) | 0.048 +/- 0.116 | 0.011 | 0.058 |
| Simple baseline (Otsu + opening) | 0.046 +/- 0.114 | 0.011 | 0.052 |
| Pipeline A / B / C (first box) | - | - | 0.091 / 0.220 / 0.077 |
| **Final pipeline** | **0.343 +/- 0.333** | **0.389** | **0.402** |

The final pipeline still misses 55 of the 90 test scenes, so a person has to check its
boxes. The causes are in `experiments/failure_final_test.md`.

![Stages of the final pipeline](experiments/figures/final_04_stages.png)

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

## Data split, baselines and image analysis

### Split

| Set | Unique scenes | Purpose |
|---|---:|---|
| Development | 209 | all tuning and baseline measurement |
| Test | 90 | used once, for the table at the top |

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
configs/                        one file per pipeline: baselines, pipeline_a/b/c, final
data/                           download helper, source and licence, frozen split
notebooks/01_image_analysis.ipynb   image analysis (executed)
notebooks/02_results.ipynb      final results and failure analysis (executed)
notebooks/02_week12_pipelines.ipynb Pipelines A/B/C on Colab
src/data.py                     loader, boxes, split, controlled degradation
src/metrics.py                  MSE, PSNR, mask/box IoU, count error
src/enhancement.py              histograms, point transforms, smoothing, sharpening
src/restoration.py              mean-type and order-statistic filters
src/frequency.py                DFT, spectrum, ideal/Butterworth/Gaussian filters
src/segmentation.py             edge detectors, point/line masks, thresholds, edge linking
src/morphology.py               morphology, hole filling, labelling, plate candidates
src/pipeline.py                 two baselines, Pipelines A/B/C, final pipeline
src/run_pipeline.py             one photo -> plate box, marked image, stage images
src/evaluate.py                 development evaluation of baselines and A/B/C
src/final_study.py              tuning and ablations of the final pipeline
src/final_evaluation.py         3 noise levels x 3 seeds; held-out test set
src/failure_final.py            causes of the failures, 20 worst scenes
src/*_study.py, enhancement_ablation.py   studies of the single stages
tests/                          hand-worked and OpenCV-matched checks
experiments/                    experiment_log.csv, tables, figures
app/                            Gradio and Streamlit demos, public demo page
report/                         report PDF, slides
```

## Setup and commands

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python data/get_dataset.py --archive /path/to/car-license-plate-DatasetNinja.tar
```

| Purpose | Command |
|---|---|
| **Reproduce the test metrics** | `python -m src.final_evaluation test` |
| Run the pipeline on a photo | `python -m src.run_pipeline photo.jpg --out output` |
| Public demo | https://huggingface.co/spaces/Hanin12/car-plate-demo (no installation) |
| Live demo | `pip install -r app/requirements.txt` then `python app/app.py` |
| Streamlit demo | `pip install -r app/requirements.txt -r app/requirements_streamlit.txt` then `streamlit run app/streamlit_app.py` |
| Unit tests | `python -m unittest discover -s tests` |
| Baselines and Pipelines A/B/C, dev split, with noise | `python -m src.evaluate` |
| Tuning and ablations of the final pipeline | `python -m src.final_study` |
| 3 noise levels x 3 seeds | `python -m src.final_evaluation noise` |
| Failure analysis | `python -m src.failure_final --split test` |
| Stage studies | `python -m src.enhancement_study`, `src.enhancement_ablation`, `src.restoration_study`, `src.segmentation_study`, `src.morphology_study` |

One seed (42), one frozen split file and pinned versions. Only
`final_evaluation test` and `failure_final --split test` read the test images, and
`final_evaluation test` stops if `configs/final.yaml` differs from the configuration
of the recorded test run. Every run adds its rows to
`experiments/experiment_log.csv`. On Colab, run the same commands; its OpenCV is
the same API.

## Team

| # | Role | Name | First work package |
|---|---|---|---|
| 1  | Tech Lead | ahmed | problem framing, repository, config, integration, review |
| 2  | Data & Baseline Engineer | jooks | loader, duplicate audit, split, metrics, both baselines |
| 3  | Enhancement Engineer | haneen | histograms, contrast, resolution/gray-level study |
| 4  | Restoration & Frequency Engineer | judy | noise model analysis, spectra, illumination study |
| 5  | Segmentation Engineer | malak | criteria audit, baseline/threshold review |
| 6  | Morphology & Evaluation Engineer | habiba | failure-case review, evaluation plan, later demo |

### Contributions

From the roles above, the commit history and the experiment log.

| Member | Files | Experiments |
|---|---|---|
| Ahmed Fayad | repository, config, README, noise models, review and merge of pull requests | split and baseline check |
| Yousif Emad | `data.py`, `metrics.py`, `evaluate.py`, baselines | baselines, noise robustness |
| Haneen Hassan | `enhancement.py` and its studies; Week 13: final pipeline, `run_pipeline.py`, `final_*.py`, CI, report | smoothing and enhancement studies, final tuning, noise and test runs |
| Judy Mohamed | `restoration.py`, `frequency.py`, tests | filter comparison (rerun on all dev scenes by Haneen) |
| Malak Emara | `segmentation.py`, `segmentation_study.py`, tests | detector and threshold studies |
| Habiba Medhat | `morphology.py`, `morphology_study.py`, `failure_analysis.py`, first demo | structuring elements, failure causes |

Pipelines A, B and C were delivered by Ahmed Fayad in the Week-12 package.

## Use of AI tools

An AI coding assistant (Claude) was used as a help with code, experiments and drafting
text, including the Week-13 integration, report and slides. Details are in the report.
Each member explains their own part.
