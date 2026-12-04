# Week 11 - pipelines under controlled degradation (development split)

Generated: 2026-12-04T16:47:47+02:00  
Split seed: 42  
Development scenes: 209; test scenes: 90 (not read)  
Noise seed: 42; every pipeline sees the same noisy pixels  
Metric: per-image bounding-box IoU against the best reference box.

## Mean IoU

| Pipeline | Clean | gaussian sigma=5 | gaussian sigma=10 | gaussian sigma=20 | salt-pepper 1% | salt-pepper 3% | salt-pepper 5% |
|---|---:|---:|---:|---:|---:|---:|---:|
| trivial | 0.0579 | 0.0561 | 0.0553 | 0.0558 | 0.0545 | 0.0543 | 0.0545 |
| simple | 0.0523 | 0.0526 | 0.0512 | 0.0478 | 0.0536 | 0.0522 | 0.0558 |

## Hit rate at IoU >= 0.5

| Pipeline | Clean | gaussian sigma=5 | gaussian sigma=10 | gaussian sigma=20 | salt-pepper 1% | salt-pepper 3% | salt-pepper 5% |
|---|---:|---:|---:|---:|---:|---:|---:|
| trivial | 0.033 | 0.033 | 0.033 | 0.038 | 0.029 | 0.029 | 0.029 |
| simple | 0.029 | 0.029 | 0.029 | 0.024 | 0.033 | 0.029 | 0.033 |

Levels: Gaussian sigma in gray levels; salt-and-pepper as the fraction of corrupted pixels. The three levels (5/10/20 and 1/3/5 %) sit around the measured noise level of the dataset (residual sigma p95 = 21.4 in the Week-10 analysis). Degradation is applied to the grayscale image the detector sees; the reference boxes are unchanged.

`pipeline_a` is not in `src/pipeline.py` yet, so its rows are missing. Rerun `python -m src.evaluate` after the Tech Lead merges Pipeline A; the table picks it up automatically.

Configuration: `configs\baselines.yaml`. Per-image rows: `experiments/robustness_dev.csv`.
