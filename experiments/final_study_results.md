# Week 13 - final pipeline: tuning and ablations (development split)

Generated: 2026-12-19T01:08:45+02:00  
Development scenes: 209; test split not read.  
Command: `python -m src.final_study`  
Metric: IoU of the single returned box against the best reference box.  
`smooth_size` is judged on the mean of the clean and the noisy column, every other factor on the clean column.

## Tuning, one factor at a time

| Factor | Value | Mean IoU | IoU, noise sigma 20 | Hit@0.5 | Kept |
|---|---|---:|---:|---:|---|
| smooth_size | 1 | 0.3740 | 0.1661 | 0.435 |  |
| smooth_size | 3 | 0.3714 | 0.3327 | 0.407 | yes |
| smooth_size | 5 | 0.3550 | 0.3412 | 0.392 |  |
| threshold | global | 0.3065 | - | 0.321 |  |
| threshold | otsu | 0.3714 | - | 0.407 | yes |
| threshold | adaptive | 0.3335 | - | 0.354 |  |
| close_widths | [9] | 0.3444 | - | 0.340 |  |
| close_widths | [15] | 0.3714 | - | 0.407 |  |
| close_widths | [21] | 0.3458 | - | 0.378 |  |
| close_widths | [9, 15] | 0.3834 | - | 0.421 | yes |
| close_widths | [9, 15, 21] | 0.3773 | - | 0.426 |  |
| close_widths | [9, 15, 21, 31] | 0.3695 | - | 0.421 |  |
| close_height | 1 | 0.3730 | - | 0.402 |  |
| close_height | 3 | 0.3834 | - | 0.421 |  |
| close_height | 5 | 0.3854 | - | 0.440 | yes |
| shape | rect | 0.3854 | - | 0.440 |  |
| shape | ellipse | 0.3940 | - | 0.431 | yes |
| shape | cross | 0.3575 | - | 0.349 |  |
| fill_holes | False | 0.3940 | - | 0.431 | yes |
| fill_holes | True | 0.3940 | - | 0.431 |  |
| pad_y | 0.0 | 0.3940 | - | 0.431 |  |
| pad_y | 0.05 | 0.4017 | - | 0.450 |  |
| pad_y | 0.1 | 0.4019 | - | 0.459 | yes |
| pad_y | 0.15 | 0.3947 | - | 0.431 |  |

## Ablations

| Question | Variant | Mean IoU | Change | IoU, noise sigma 20 | Hit@0.5 |
|---|---|---:|---:|---:|---:|
| - | final configuration | 0.4019 | +0.0000 | 0.3576 | 0.459 |
| Does smoothing help? | no smoothing | 0.4211 | +0.0192 | 0.2018 | 0.493 |
| Spatial or frequency-domain smoothing? | frequency-domain Gaussian | 0.4058 | +0.0039 | 0.3608 | 0.459 |
| Which spatial filter? | median 3x3 | 0.3781 | -0.0238 | 0.3383 | 0.426 |
| Which spatial filter? | mean 3x3 | 0.3801 | -0.0218 | 0.3726 | 0.431 |
| Which edge detector? | Sobel magnitude | 0.1846 | -0.2173 | 0.1872 | 0.167 |
| Which edge detector? | Prewitt magnitude | 0.1846 | -0.2173 | 0.1883 | 0.167 |
| Which edge detector? | Roberts magnitude | 0.2091 | -0.1928 | 0.1705 | 0.187 |
| Which edge detector? | Laplacian | 0.1326 | -0.2693 | 0.0038 | 0.124 |
| Which edge detector? | LoG | 0.1382 | -0.2637 | 0.0519 | 0.124 |
| Which edge detector? | vertical line mask | 0.4185 | +0.0166 | 0.1814 | 0.507 |
| Does morphology help? | no morphology | 0.0501 | -0.3518 | 0.0427 | 0.024 |
| Closing or edge linking? | row-wise edge linking | 0.3871 | -0.0148 | 0.3618 | 0.435 |
| Closing then opening, or the reverse? | opening then closing | 0.2238 | -0.1781 | 0.1876 | 0.196 |
| How is the box chosen? | largest candidate | 0.1465 | -0.2554 | 0.1591 | 0.158 |
| Which score term matters? | score without aspect | 0.3940 | -0.0079 | 0.3581 | 0.445 |
| Which score term matters? | score without size | 0.3530 | -0.0489 | 0.3108 | 0.392 |
| Which score term matters? | score without position | 0.3626 | -0.0393 | 0.3251 | 0.416 |
| Which score term matters? | score without contrast | 0.3807 | -0.0211 | 0.3424 | 0.440 |

## Chosen configuration (`configs/final.yaml`)

```yaml
impulse_limit: 0.003
smoothing: gaussian
smooth_size: 3
edge: sobel_x
threshold: otsu
close_widths: [9, 15]
close_height: 5
shape: ellipse
open_size: 3
fill_holes: false
pad_y: 0.1
```

![Study](figures/final_01_study.png)
