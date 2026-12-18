# Week 11 - pipelines under controlled degradation (development split)

Generated: 2026-12-18T05:55:08+02:00  
Split seed: 42  
Development scenes: 209; test scenes: 90 (not read)  
Noise seed: 42; every pipeline sees the same noisy pixels  
Metric: per-image bounding-box IoU against the best reference box.

## Mean IoU

| Pipeline | Clean | gaussian sigma=5 | gaussian sigma=10 | gaussian sigma=20 | salt-pepper 1% | salt-pepper 3% | salt-pepper 5% |
|---|---:|---:|---:|---:|---:|---:|---:|
| trivial | 0.0579 | 0.0561 | 0.0553 | 0.0558 | 0.0545 | 0.0543 | 0.0545 |
| simple | 0.0523 | 0.0526 | 0.0512 | 0.0478 | 0.0536 | 0.0522 | 0.0558 |
| pipeline_a | 0.3302 | 0.3383 | 0.3256 | 0.2384 | 0.1916 | 0.0207 | 0.0010 |
| pipeline_b | 0.4434 | 0.4416 | 0.4442 | 0.4141 | 0.3739 | 0.1229 | 0.0230 |
| pipeline_c | 0.2275 | 0.2289 | 0.2136 | 0.1023 | 0.1462 | 0.0365 | 0.0148 |

## Hit rate at IoU >= 0.5

| Pipeline | Clean | gaussian sigma=5 | gaussian sigma=10 | gaussian sigma=20 | salt-pepper 1% | salt-pepper 3% | salt-pepper 5% |
|---|---:|---:|---:|---:|---:|---:|---:|
| trivial | 0.033 | 0.033 | 0.033 | 0.038 | 0.029 | 0.029 | 0.029 |
| simple | 0.029 | 0.029 | 0.029 | 0.024 | 0.033 | 0.029 | 0.033 |
| pipeline_a | 0.349 | 0.344 | 0.344 | 0.234 | 0.158 | 0.005 | 0.000 |
| pipeline_b | 0.474 | 0.469 | 0.483 | 0.455 | 0.402 | 0.077 | 0.010 |
| pipeline_c | 0.211 | 0.220 | 0.196 | 0.077 | 0.110 | 0.010 | 0.010 |

Levels: Gaussian sigma in gray levels; salt-and-pepper as the fraction of corrupted pixels. The three levels (5/10/20 and 1/3/5 %) sit around the measured noise level of the dataset (residual sigma p95 = 21.4 in the Week-10 analysis). Degradation is applied to the grayscale image the detector sees; the reference boxes are unchanged.

Configuration: `configs\baselines.yaml`. Per-image rows: `experiments/robustness_dev.csv`.
