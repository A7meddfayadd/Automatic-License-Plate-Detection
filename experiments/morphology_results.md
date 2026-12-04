# Week 11 - morphology structuring-element study (development split)

Generated: 2026-12-04T22:32:46+02:00  
Development scenes: 209; test split not read.  
Command: `python -m src.morphology_study`  
Metric: box IoU of the selected plate against the best reference box; hit rate at IoU >= 0.5.

**Edge mask is a temporary stand-in** (Gaussian 3x3 -> |Sobel gx| -> Otsu) until the segmentation stage is merged; re-run this command then.

Baselines for comparison (Week 10): trivial 0.0579, simple 0.0523 mean IoU.

## closing width (px)

| Value | Configuration | Mean IoU | Median IoU | Hit@0.5 | ms/image |
|---:|---|---:|---:|---:|---:|
| 5 | close 5x3, open 3x3, max area 20000 | 0.1977 | 0.0000 | 0.167 | 3.0 |
| 9 | close 9x3, open 3x3, max area 20000 | 0.2418 | 0.0000 | 0.254 | 3.6 |
| 15 **(kept)** | close 15x3, open 3x3, max area 20000 | 0.2445 | 0.0000 | 0.268 | 4.6 |
| 21 | close 21x3, open 3x3, max area 20000 | 0.2017 | 0.0000 | 0.215 | 5.8 |
| 27 | close 27x3, open 3x3, max area 20000 | 0.1736 | 0.0000 | 0.182 | 5.9 |

## closing height (px)

| Value | Configuration | Mean IoU | Median IoU | Hit@0.5 | ms/image |
|---:|---|---:|---:|---:|---:|
| 1 | close 15x1, open 3x3, max area 20000 | 0.2026 | 0.0000 | 0.220 | 2.8 |
| 3 **(kept)** | close 15x3, open 3x3, max area 20000 | 0.2445 | 0.0000 | 0.268 | 4.7 |
| 5 | close 15x5, open 3x3, max area 20000 | 0.2406 | 0.0000 | 0.273 | 7.0 |

## opening size (px, 0 = none)

| Value | Configuration | Mean IoU | Median IoU | Hit@0.5 | ms/image |
|---:|---|---:|---:|---:|---:|
| 0 | close 15x3, no open, max area 20000 | 0.2264 | 0.0000 | 0.254 | 3.9 |
| 3 **(kept)** | close 15x3, open 3x3, max area 20000 | 0.2445 | 0.0000 | 0.268 | 4.6 |
| 5 | close 15x3, open 5x5, max area 20000 | 0.1770 | 0.0000 | 0.191 | 5.8 |

## max box area (px, 0 = none)

| Value | Configuration | Mean IoU | Median IoU | Hit@0.5 | ms/image |
|---:|---|---:|---:|---:|---:|
| 10000 | close 15x3, open 3x3, max area 10000 | 0.2353 | 0.0000 | 0.263 | 4.5 |
| 20000 **(kept)** | close 15x3, open 3x3, max area 20000 | 0.2445 | 0.0000 | 0.268 | 4.6 |
| 40000 | close 15x3, open 3x3, max area 40000 | 0.2390 | 0.0000 | 0.263 | 4.4 |
| 0 | close 15x3, open 3x3, no max area | 0.2211 | 0.0038 | 0.239 | 4.4 |

## Chosen configuration

**close 15x3, open 3x3, max area 20000**: mean IoU 0.2445, hit rate 0.268 (start 0.2445 / 0.268).

## Figures

![Element study](figures/morph_01_element_study.png)

![Stages](figures/morph_02_stages.png)

## Findings

- The closing element must be wide and short: it joins the characters of a plate horizontally (gaps of a few pixels) without merging the plate with the bumper or grille above and below it.
- Too narrow an element leaves the characters as separate blobs that fail the aspect-ratio test; too wide an element merges the plate with neighbouring edges (headlights, grille) into a box that is too large.
- A small opening removes isolated edge pixels; a larger one also erodes thin plates away.
- Limiting the box area rejects large textured regions (trees, grilles) that otherwise win as the largest candidate.
- All numbers depend on the stand-in edge mask and must be re-measured with the real segmentation output.
