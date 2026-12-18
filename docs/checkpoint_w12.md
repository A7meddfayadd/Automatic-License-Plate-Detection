# Week 12 checkpoint: stages working

> **Updated in Week 13.** The evaluator used to score the best of up to six boxes. It now
> scores the first box, which is the one a user gets, and keeps the old value as
> `iou_any`. The table shows both. The final pipeline and the test results came later:
> see `report/report.pdf`.

Course checkpoint evidence for the Car License Plate Localization project.
All reported scores below are from the frozen development split (209 scenes).
The 90-scene test split was not read.

## End-to-end pipelines

`src.pipeline` now provides three callable image-to-box pipelines with
intermediate images in `PipelineResult.stages`:

| Pipeline | Stages |
|---|---|
| A | Sobel magnitude -> Otsu -> horizontal closing -> opening -> candidate filtering |
| B | Gaussian smoothing -> vertical Sobel response -> Otsu -> closing/opening -> candidate filtering |
| C | Gaussian smoothing -> LoG response -> Otsu -> closing/opening -> candidate filtering |

Parameters are stored in `configs/pipeline_a.yaml`, `pipeline_b.yaml` and
`pipeline_c.yaml`; `src.evaluate` passes those settings to the pipeline runners and includes them in robustness experiment-log
rows. The evaluator accepts multiple candidate boxes.

## Development comparison

| Method | IoU, first box | Hit@0.5 | IoU, best of all boxes | Mean count error |
|---|---:|---:|---:|---:|
| Fixed-threshold baseline | 0.0579 | 0.033 | 0.0579 | 0.105 |
| Otsu + opening baseline | 0.0523 | 0.029 | 0.0523 | 0.105 |
| Pipeline A | 0.0905 | 0.072 | 0.3302 | 4.646 |
| Pipeline B | 0.2199 | 0.239 | 0.4434 | 4.033 |
| Pipeline C | 0.0769 | 0.057 | 0.2275 | 3.852 |

Pipeline B is the best of the three, but it ranks its boxes badly and returns too many.
Both were the starting point for Week 13.

The full clean/noise comparison is in `experiments/robustness_dev_results.md`;
per-image rows are in `experiments/robustness_dev.csv`. The shared
`experiments/experiment_log.csv` contains the runs and seed information.

## Implementation checks

The project tests include hand-worked examples and comparisons with OpenCV
for enhancement, segmentation, morphology, and the added restoration checks.
The frequency tests check a small DFT/inverse-DFT round trip and hand-worked
Butterworth transfer values. Run them with
`python -m unittest discover -s tests`.

The restoration and frequency implementations now live under `src/`. The
restoration experiment runner loads the real development split; it no longer
uses a synthetic image as its default run.

## Reproduce in Colab

Use `notebooks/02_week12_pipelines.ipynb`. It clones the `main` branch, installs
the pinned dependencies, prompts for the DatasetNinja archive if it is not
already present, verifies the canonical split, runs the checks and produces
the development comparison and visual stage output.
