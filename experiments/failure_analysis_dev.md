# Failure analysis (dev split)

Pipeline: stand-in Pipeline A (close 15x3, open 3x3, max area 20000); edge mask is a temporary stand-in until segmentation is merged.  
Command: `python -m src.failure_analysis --split dev`  
Scenes: 209; failures (IoU < 0.5): 153 (73%).

| Cause | Failures | Share | Suggested fix |
|---|---:|---:|---|
| plate larger than max area | 7 | 5% | scale the area limit with image size, or run candidates at two scales |
| found but not selected | 39 | 25% | rank candidates by edge density or character count instead of area |
| no plate edges | 0 | 0% | segmentation: lower threshold or contrast stretch before edges (low-contrast plates) |
| merged with background | 59 | 39% | shorter closing element, or split blobs by vertical projection |
| fragmented | 34 | 22% | wider closing for large plates, or close at a lower resolution |
| rejected by filters | 14 | 9% | relax the aspect range or area limit for tilted or two-line plates |

## Successes against failures

| Group | Scenes | Median plate width (px) | Median gray std | Multi-plate scenes |
|---|---:|---:|---:|---:|
| hit (IoU >= 0.5) | 56 | 112 | 67.7 | 1 |
| failure | 153 | 65 | 65.1 | 15 |

## Ten worst scenes

| Image | IoU | Plate width (px) | Candidates | Cause |
|---|---:|---:|---:|---|
| Cars199.png | 0.000 | 251 | 0 | rejected by filters |
| Cars64.png | 0.000 | 205 | 2 | fragmented |
| Cars118.png | 0.000 | 201 | 5 | fragmented |
| Cars154.png | 0.000 | 194 | 8 | fragmented |
| Cars107.png | 0.000 | 170 | 1 | rejected by filters |
| Cars299.png | 0.000 | 169 | 4 | found but not selected |
| Cars109.png | 0.000 | 163 | 6 | found but not selected |
| Cars279.png | 0.000 | 160 | 9 | merged with background |
| Cars12.png | 0.000 | 155 | 6 | found but not selected |
| Cars140.png | 0.000 | 141 | 5 | found but not selected |

![Failure examples](figures/fail_01_examples_dev.png)
