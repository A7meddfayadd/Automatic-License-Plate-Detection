# Week 11 - Segmentation study (development split)

Generated: 2026-12-11T00:42:08+02:00
Split: frozen development split only (seed 42); test split was not read.
Metric: mean per-image bounding-box IoU; hit rate uses IoU >= 0.5.
All variants use the same morphology post-processing (closing 15x3, opening 3x3, plate-shaped component filters).

## Edge detector comparison

| Detector | Mean IoU | Median IoU | Hit@0.5 | ms/image |
|---|---:|---:|---:|---:|
| sobel | 0.0819 | 0.0059 | 0.067 | 16.47 |
| prewitt | 0.0799 | 0.0060 | 0.072 | 15.20 |
| log | 0.0644 | 0.0123 | 0.038 | 17.65 |

Best detector in this run: **sobel** (mean IoU 0.0819).

## Thresholding comparison (Sobel edge-strength image)

| Method | Parameters | Mean IoU | Median IoU | Hit@0.5 | ms/image |
|---|---|---:|---:|---:|---:|
| global | T=80 | 0.1177 | 0.0000 | 0.115 | 21.95 |
| otsu | Otsu | 0.0819 | 0.0059 | 0.067 | 15.89 |
| adaptive | block=11, C=2 | 0.0289 | 0.0000 | 0.010 | 19.83 |

Best threshold method in this run: **global** (mean IoU 0.1177).

## Interpretation and scope

Detector comparison uses Otsu thresholding for every edge response, so the detector is the changing factor. Threshold comparison uses the same Sobel edge-strength input, so only thresholding changes. Results are development-set measurements, not test-set claims. Hough transform and edge linking are intentionally deferred to Week 12.
