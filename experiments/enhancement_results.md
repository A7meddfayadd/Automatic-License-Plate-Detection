# Week 11 - enhancement results (development split)

Generated: 2026-12-03T22:50:37+02:00 by `python -m src.enhancement_study`  
Author: haneen (Enhancement Engineer)  
Data: 209 development scenes (canonical copies); the test split is not read.  
Noise: `src.data.degrade_image`, seed = 42 + scene index.  
Metric: PSNR = 10 log10(255^2 / MSE) between the clean image and the filtered noisy image (`src.metrics`), mean +/- std over the scenes.  
Border handling: reflect-101 for mean and Gaussian, replicate for median (identical to the OpenCV functions they are checked against).

## 1. Kernel-size study: mean PSNR (dB)

### gaussian noise

| Filter | k | sigma=10 | sigma=20 | sigma=30 | ms/image |
|---|---:|---:|---:|---:|---:|
| noisy input | - | 28.36 | 22.52 | 19.19 | - |
| mean | 3 | 27.64 +/- 2.49 | 26.32 +/- 1.90 | 24.84 +/- 1.44 | 9.4 |
| mean | 5 | 24.13 +/- 2.37 | 23.81 +/- 2.22 | 23.33 +/- 2.03 | 18.1 |
| mean | 7 | 22.40 +/- 2.23 | 22.25 +/- 2.18 | 22.00 +/- 2.09 | 32.3 |
| gaussian | 3 | **29.55 +/- 2.18** | **27.30 +/- 1.41** | **25.19 +/- 0.96** | 9.2 |
| gaussian | 5 | 27.10 +/- 2.42 | 26.23 +/- 2.03 | 25.12 +/- 1.66 | 18.3 |
| gaussian | 7 | 25.48 +/- 2.37 | 25.03 +/- 2.18 | 24.38 +/- 1.94 | 31.5 |
| median | 3 | 28.71 +/- 2.40 | 26.38 +/- 1.59 | 24.33 +/- 1.13 | 25.7 |
| median | 5 | 25.44 +/- 2.57 | 24.75 +/- 2.21 | 23.92 +/- 1.89 | 66.9 |
| median | 7 | 23.54 +/- 2.43 | 23.23 +/- 2.25 | 22.81 +/- 2.06 | 116.2 |

### salt_pepper noise

| Filter | k | 2% | 5% | 10% | ms/image |
|---|---:|---:|---:|---:|---:|
| noisy input | - | 21.78 | 17.79 | 14.77 | - |
| mean | 3 | 26.14 +/- 1.86 | 24.16 +/- 1.31 | 21.93 +/- 0.95 | 9.2 |
| mean | 5 | 23.79 +/- 2.21 | 23.10 +/- 1.94 | 21.96 +/- 1.59 | 17.9 |
| mean | 7 | 22.25 +/- 2.16 | 21.89 +/- 2.03 | 21.17 +/- 1.79 | 31.7 |
| gaussian | 3 | 27.00 +/- 1.37 | 24.26 +/- 0.90 | 21.61 +/- 0.68 | 9.0 |
| gaussian | 5 | 26.13 +/- 2.00 | 24.60 +/- 1.52 | 22.66 +/- 1.15 | 17.9 |
| gaussian | 7 | 25.00 +/- 2.15 | 24.06 +/- 1.82 | 22.64 +/- 1.46 | 31.4 |
| median | 3 | **30.12 +/- 3.27** | **29.66 +/- 3.12** | **28.65 +/- 2.82** | 20.4 |
| median | 5 | 25.69 +/- 2.77 | 25.60 +/- 2.74 | 25.37 +/- 2.68 | 55.3 |
| median | 7 | 23.62 +/- 2.52 | 23.57 +/- 2.51 | 23.47 +/- 2.49 | 96.6 |

Bold = best filter for that noise level.

## 2. Best filter per noise type and level

| Noise | Level | Best filter | Mean PSNR (dB) | Gain over noisy input (dB) |
|---|---|---|---:|---:|
| gaussian | sigma=10 | gaussian 3x3 | 29.55 | +1.19 |
| gaussian | sigma=20 | gaussian 3x3 | 27.30 | +4.79 |
| gaussian | sigma=30 | gaussian 3x3 | 25.19 | +6.00 |
| salt_pepper | 2% | median 3x3 | 30.12 | +8.34 |
| salt_pepper | 5% | median 3x3 | 29.66 | +11.87 |
| salt_pepper | 10% | median 3x3 | 28.65 | +13.88 |

## 3. Filter chosen for Pipeline A

Chosen: **gaussian 3x3**, the best filter at the realistic noise setting gaussian sigma=10 (Week-10 analysis: residual noise sigma about 13.6 on the raw photos), mean PSNR 29.55 dB.

## 4. Figures

- Kernel-size study (PSNR vs k): `experiments/figures/enh_01_kernel_size_study.png`
- Plate region after each filter: `experiments/figures/enh_02_smoothing_examples.png`
- Pipeline A before/after: `experiments/figures/enh_03_pipeline_a_before_after.png`

## 5. Findings

1. **Small kernels win.** For every noise type and level the best filter uses a 3x3 kernel, and PSNR falls as k grows to 5 and 7.  A median plate is only 69 x 25 px with character strokes a few pixels wide, so larger windows blur real detail faster than they remove noise (over-smoothing).
2. **Gaussian noise -> Gaussian 3x3.** It is best at sigma 10, 20 and 30 (+1.2 to +6.0 dB over the noisy input).  At sigma 10 a 3x3 mean filter (27.64 dB) is *worse* than no filtering (28.36 dB): its flat weights blur edges as much as they reduce noise, while the Gaussian weights favour the centre pixel.
3. **Salt-and-pepper noise -> median 3x3**, by a wide margin (+8.3 to +13.9 dB). Linear filters only spread each 0/255 impulse over the window (mean 3x3 at 10 %: 21.93 dB vs median 3x3: 28.65 dB); the median discards it.
4. **Bigger kernels only pay off for linear filters under heavy noise.** At sigma 30 Gaussian 5x5 is within 0.1 dB of 3x3, and at 10 % salt-and-pepper Gaussian 5x5 beats 3x3, but neither beats the 3x3 winners above.
5. **Cost.** Gaussian 3x3 takes about 9 ms per image and median 3x3 about 20-26 ms (NumPy implementations); median 7x7 takes about 100 ms.  All are far inside the 10-minute Colab budget.
6. **Decision for Pipeline A:** smooth with **Gaussian 3x3** before the Sobel gradient, because the noise in the raw photos is Gaussian-like (Week-10 residual sigma about 13.6).  Keep **median 3x3** for impulse noise in the robustness runs.  Do not use k >= 5 on this dataset.
7. **Limitation.** PSNR measures how close the filtered image is to the clean one, not whether the plate is found, and the 'clean' photos already carry their own noise.  The effect on IoU is measured in the with/without enhancement ablation once Pipeline A runs end to end.

Per-configuration numbers: `experiments/enhancement_smoothing_dev.csv`; log rows `W11-ENH-*` in `experiments/experiment_log.csv`.
