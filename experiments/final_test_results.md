# Week 13 - held-out test set

Generated: 2026-12-18T17:10:54+02:00  
Test scenes: 90. Configuration SHA-256: `a7e661871a7336bfdb81e02e11dfab497255fde0414ae08b46a41012ffb9cd06`  
Command: `python -m src.final_evaluation test`  
Metric: IoU of the single returned box against the best reference box.

| Pipeline | Mean IoU | Std | Median | Hit@0.5 | Best image | Worst image | Mean count error | ms/image |
|---|---:|---:|---:|---:|---|---|---:|---:|
| trivial | 0.0477 | 0.1161 | 0.0077 | 0.011 | Cars176.png (0.828) | Cars104.png (0.000) | 0.122 | 5.0 |
| simple | 0.0464 | 0.1137 | 0.0086 | 0.011 | Cars176.png (0.832) | Cars104.png (0.000) | 0.122 | 3.9 |
| final | 0.3427 | 0.3331 | 0.2898 | 0.389 | Cars349.png (0.935) | Cars106.png (0.000) | 0.122 | 121.8 |

## Time per stage, final pipeline

| Stage | Mean ms |
|---|---:|
| impulse check | 31.5 |
| smoothing | 18.8 |
| edges and threshold | 20.4 |
| morphology | 19.5 |
| selection | 30.4 |

Every test image with its box is in `final_test_per_image.csv`.

![Test](figures/final_03_test.png)
