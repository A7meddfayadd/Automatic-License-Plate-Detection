# Week 11 - pipelines under controlled degradation (development split)

Generated: 2026-12-18T17:06:53+02:00  
Split seed: 42  
Development scenes: 209; test scenes: 90 (not read)  
Noise seed: 42; every pipeline sees the same noisy pixels  
Metric: IoU of the first returned box against the best reference box.

## Mean IoU

| Pipeline | Clean | gaussian sigma=5 | gaussian sigma=10 | gaussian sigma=20 | salt-pepper 1% | salt-pepper 3% | salt-pepper 5% |
|---|---:|---:|---:|---:|---:|---:|---:|
| trivial | 0.0579 | 0.0561 | 0.0553 | 0.0558 | 0.0545 | 0.0543 | 0.0545 |
| simple | 0.0523 | 0.0526 | 0.0512 | 0.0478 | 0.0536 | 0.0522 | 0.0558 |
| pipeline_a | 0.0905 | 0.0918 | 0.0899 | 0.0864 | 0.0620 | 0.0154 | 0.0009 |
| pipeline_b | 0.2199 | 0.2042 | 0.2144 | 0.1835 | 0.1894 | 0.0781 | 0.0148 |
| pipeline_c | 0.0769 | 0.0771 | 0.0711 | 0.0521 | 0.0689 | 0.0213 | 0.0106 |

## Upper limit: best of all returned boxes (clean images)

Pipelines A, B and C return up to 6 boxes. This column picks the best of them with the help of the reference, so it shows what a perfect selection stage could reach; it is not a result of the pipeline.

| Pipeline | First box | Best of all boxes | Mean count error |
|---|---:|---:|---:|
| trivial | 0.0579 | 0.0579 | 0.105 |
| simple | 0.0523 | 0.0523 | 0.105 |
| pipeline_a | 0.0905 | 0.3302 | 4.646 |
| pipeline_b | 0.2199 | 0.4434 | 4.033 |
| pipeline_c | 0.0769 | 0.2275 | 3.852 |

## Hit rate at IoU >= 0.5

| Pipeline | Clean | gaussian sigma=5 | gaussian sigma=10 | gaussian sigma=20 | salt-pepper 1% | salt-pepper 3% | salt-pepper 5% |
|---|---:|---:|---:|---:|---:|---:|---:|
| trivial | 0.033 | 0.033 | 0.033 | 0.038 | 0.029 | 0.029 | 0.029 |
| simple | 0.029 | 0.029 | 0.029 | 0.024 | 0.033 | 0.029 | 0.033 |
| pipeline_a | 0.072 | 0.072 | 0.077 | 0.081 | 0.024 | 0.005 | 0.000 |
| pipeline_b | 0.239 | 0.220 | 0.239 | 0.191 | 0.206 | 0.043 | 0.000 |
| pipeline_c | 0.057 | 0.062 | 0.048 | 0.029 | 0.043 | 0.005 | 0.005 |

Levels: Gaussian sigma in gray levels; salt-and-pepper as the fraction of corrupted pixels. The three levels (5/10/20 and 1/3/5 %) sit around the measured noise level of the dataset (residual sigma p95 = 21.4 in the Week-10 analysis). Degradation is applied to the grayscale image the detector sees; the reference boxes are unchanged.

Configuration: `configs\baselines.yaml`. Per-image rows: `experiments/robustness_dev.csv`.
