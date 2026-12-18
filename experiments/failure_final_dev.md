# Week 13 - failure analysis of the final pipeline (dev split)

Generated: 2026-12-18T17:17:32+02:00  
Command: `python -m src.failure_final --split dev`  
Scenes: 209; failures (IoU < 0.5): 113 (54%).

| Cause | Stage responsible | Failures | Share |
|---|---|---:|---:|
| found but not selected | selection | 34 | 30% |
| no plate edges | segmentation | 0 | 0% |
| merged with background | morphology | 26 | 23% |
| fragmented | morphology | 38 | 34% |
| loose box | morphology | 15 | 13% |

## Image properties (medians)

| Group | Scenes | Plate width (px) | Gray std in plate | Laplacian variance |
|---|---:|---:|---:|---:|
| hit | 96 | 88 | 56 | 1094 |
| failure | 113 | 57 | 54 | 1325 |

## The 20 worst scenes

| Image | IoU | Cause | Plates | Candidates | Plate width (px) | Gray std in plate |
|---|---:|---|---:|---:|---:|---:|
| Cars60.png | 0.000 | found but not selected | 1 | 7 | 319 | 53 |
| Cars291.png | 0.000 | fragmented | 1 | 10 | 144 | 45 |
| Cars67.png | 0.000 | found but not selected | 1 | 17 | 139 | 50 |
| Cars422.png | 0.000 | found but not selected | 1 | 6 | 137 | 65 |
| Cars394.png | 0.000 | merged with background | 1 | 8 | 119 | 46 |
| Cars392.png | 0.000 | found but not selected | 1 | 14 | 116 | 49 |
| Cars241.png | 0.000 | found but not selected | 1 | 11 | 115 | 39 |
| Cars192.png | 0.000 | found but not selected | 1 | 6 | 103 | 99 |
| Cars281.png | 0.000 | loose box | 1 | 0 | 92 | 38 |
| Cars416.png | 0.000 | loose box | 1 | 10 | 84 | 50 |
| Cars164.png | 0.000 | found but not selected | 1 | 21 | 79 | 45 |
| Cars314.png | 0.000 | found but not selected | 1 | 15 | 79 | 88 |
| Cars322.png | 0.000 | fragmented | 1 | 10 | 76 | 48 |
| Cars45.png | 0.000 | found but not selected | 1 | 14 | 76 | 51 |
| Cars125.png | 0.000 | found but not selected | 1 | 13 | 75 | 69 |
| Cars83.png | 0.000 | found but not selected | 1 | 43 | 75 | 73 |
| Cars258.png | 0.000 | found but not selected | 1 | 12 | 72 | 59 |
| Cars296.png | 0.000 | fragmented | 1 | 15 | 71 | 43 |
| Cars246.png | 0.000 | found but not selected | 1 | 17 | 63 | 54 |
| Cars329.png | 0.000 | fragmented | 1 | 14 | 58 | 81 |

![Worst scenes](figures/fail_02_worst20_dev.png)

![Stages](figures/fail_03_stages_dev.png)
