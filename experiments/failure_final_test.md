# Week 13 - failure analysis of the final pipeline (test split)

Generated: 2026-12-18T17:11:33+02:00  
Command: `python -m src.failure_final --split test`  
Scenes: 90; failures (IoU < 0.5): 55 (61%).

| Cause | Stage responsible | Failures | Share |
|---|---|---:|---:|
| found but not selected | selection | 16 | 29% |
| no plate edges | segmentation | 0 | 0% |
| merged with background | morphology | 12 | 22% |
| fragmented | morphology | 22 | 40% |
| loose box | morphology | 5 | 9% |

## Image properties (medians)

| Group | Scenes | Plate width (px) | Gray std in plate | Laplacian variance |
|---|---:|---:|---:|---:|
| hit | 35 | 76 | 56 | 1266 |
| failure | 55 | 62 | 55 | 1356 |

## The 20 worst scenes

| Image | IoU | Cause | Plates | Candidates | Plate width (px) | Gray std in plate |
|---|---:|---|---:|---:|---:|---:|
| Cars375.png | 0.000 | found but not selected | 1 | 10 | 156 | 52 |
| Cars172.png | 0.000 | fragmented | 1 | 26 | 128 | 66 |
| Cars207.png | 0.000 | merged with background | 1 | 6 | 118 | 70 |
| Cars373.png | 0.000 | found but not selected | 1 | 3 | 103 | 36 |
| Cars142.png | 0.000 | fragmented | 1 | 13 | 95 | 31 |
| Cars120.png | 0.000 | merged with background | 1 | 18 | 91 | 80 |
| Cars208.png | 0.000 | fragmented | 1 | 11 | 90 | 44 |
| Cars257.png | 0.000 | found but not selected | 1 | 11 | 74 | 47 |
| Cars23.png | 0.000 | fragmented | 1 | 10 | 70 | 26 |
| Cars267.png | 0.000 | fragmented | 1 | 9 | 69 | 58 |
| Cars162.png | 0.000 | merged with background | 1 | 16 | 67 | 78 |
| Cars21.png | 0.000 | fragmented | 1 | 14 | 64 | 38 |
| Cars15.png | 0.000 | found but not selected | 1 | 11 | 62 | 52 |
| Cars106.png | 0.000 | fragmented | 4 | 21 | 54 | 90 |
| Cars391.png | 0.000 | found but not selected | 1 | 18 | 50 | 45 |
| Cars290.png | 0.000 | merged with background | 1 | 13 | 47 | 74 |
| Cars390.png | 0.000 | fragmented | 2 | 8 | 43 | 35 |
| Cars359.png | 0.000 | fragmented | 1 | 18 | 38 | 56 |
| Cars407.png | 0.000 | fragmented | 1 | 14 | 35 | 86 |
| Cars70.png | 0.000 | fragmented | 1 | 18 | 34 | 29 |

![Worst scenes](figures/fail_02_worst20_test.png)

![Stages](figures/fail_03_stages_test.png)
