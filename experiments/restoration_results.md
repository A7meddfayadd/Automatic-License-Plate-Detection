# Week 12 - restoration and frequency-domain study (development split)

Generated: 2026-12-18T16:53:18+02:00  
Development scenes: 209; test split not read.  
Command: `python -m src.restoration_study`  
Metric: PSNR (dB) and MSE between the clean and the restored image (`src.metrics`), mean over the scenes.

## Mean PSNR (dB)

| Filter | gaussian 10 | gaussian 20 | gaussian 30 | salt-pepper 2% | salt-pepper 5% | salt-pepper 10% |
|---|---:|---:|---:|---:|---:|---:|
| none | 28.36 | 22.52 | 19.19 | 21.78 | 17.79 | 14.77 |
| mean 3x3 | 27.64 | 26.32 | 24.84 | 26.14 | 24.16 | 21.93 |
| gaussian 3x3 | 29.55 | 27.30 | 25.19 | 27.00 | 24.26 | 21.61 |
| median 3x3 | 28.62 | 26.33 | 24.30 | 29.98 | 29.54 | 28.56 |
| max 3x3 | 18.13 | 15.72 | 13.58 | 13.51 | 10.52 | 8.20 |
| min 3x3 | 18.24 | 15.91 | 13.94 | 14.96 | 12.24 | 10.05 |
| midpoint 3x3 | 25.14 | 23.91 | 22.32 | 18.19 | 15.23 | 13.19 |
| alpha-trimmed 3x3 d=2 | 28.58 | 26.76 | 25.00 | 29.37 | 28.80 | 27.38 |
| ideal LPF D0=20 | 20.39 | 20.34 | 20.24 | 20.35 | 20.22 | 19.87 |
| ideal LPF D0=40 | 23.45 | 23.19 | 22.80 | 23.19 | 22.64 | 21.66 |
| ideal LPF D0=80 | 27.52 | 25.81 | 24.08 | 25.60 | 23.31 | 20.95 |
| ideal LPF D0=120 | 29.49 | 25.55 | 22.73 | 25.03 | 21.55 | 18.68 |
| butterworth LPF D0=20 | 21.21 | 21.14 | 20.99 | 21.14 | 20.93 | 20.46 |
| butterworth LPF D0=40 | 24.52 | 24.22 | 23.75 | 24.21 | 23.54 | 22.40 |
| butterworth LPF D0=80 | 28.89 | 27.03 | 25.17 | 26.78 | 24.34 | 21.84 |
| butterworth LPF D0=120 | 30.76 | 26.74 | 23.87 | 26.21 | 22.67 | 19.73 |
| gaussian LPF D0=20 | 21.81 | 21.70 | 21.50 | 21.70 | 21.41 | 20.82 |
| gaussian LPF D0=40 | 25.32 | 24.88 | 24.24 | 24.84 | 23.93 | 22.53 |
| gaussian LPF D0=80 | 29.59 | 27.15 | 24.94 | 26.81 | 23.97 | 21.29 |
| gaussian LPF D0=120 | 30.81 | 26.38 | 23.38 | 25.81 | 22.13 | 19.15 |

## Mean MSE

| Filter | gaussian 10 | gaussian 20 | gaussian 30 | salt-pepper 2% | salt-pepper 5% | salt-pepper 10% |
|---|---:|---:|---:|---:|---:|---:|
| none | 95 | 365 | 786 | 433 | 1086 | 2174 |
| mean 3x3 | 133 | 169 | 227 | 175 | 263 | 428 |
| gaussian 3x3 | 83 | 128 | 202 | 137 | 250 | 455 |
| median 3x3 | 106 | 164 | 251 | 87 | 94 | 113 |
| max 3x3 | 1075 | 1791 | 2893 | 2984 | 5951 | 10155 |
| min 3x3 | 1047 | 1714 | 2663 | 2185 | 4111 | 6845 |
| midpoint 3x3 | 231 | 290 | 403 | 998 | 1965 | 3156 |
| alpha-trimmed 3x3 d=2 | 108 | 151 | 217 | 96 | 106 | 138 |
| ideal LPF D0=20 | 653 | 661 | 675 | 658 | 677 | 726 |
| ideal LPF D0=40 | 330 | 346 | 374 | 346 | 386 | 471 |
| ideal LPF D0=80 | 132 | 183 | 265 | 192 | 315 | 538 |
| ideal LPF D0=120 | 79 | 187 | 355 | 211 | 469 | 911 |
| butterworth LPF D0=20 | 542 | 552 | 569 | 551 | 575 | 633 |
| butterworth LPF D0=40 | 259 | 275 | 301 | 275 | 314 | 398 |
| butterworth LPF D0=80 | 96 | 138 | 205 | 146 | 248 | 437 |
| butterworth LPF D0=120 | 59 | 141 | 272 | 160 | 361 | 712 |
| gaussian LPF D0=20 | 474 | 486 | 506 | 485 | 514 | 582 |
| gaussian LPF D0=40 | 217 | 236 | 268 | 237 | 285 | 383 |
| gaussian LPF D0=80 | 80 | 132 | 214 | 142 | 268 | 496 |
| gaussian LPF D0=120 | 56 | 152 | 303 | 174 | 407 | 810 |

## Best filter per condition

| Noise | Best spatial | PSNR | Best frequency | PSNR | Spatial advantage |
|---|---|---:|---|---:|---:|
| gaussian 10 | gaussian 3x3 | 29.55 | gaussian LPF D0=120 | 30.81 | -1.26 dB |
| gaussian 20 | gaussian 3x3 | 27.30 | gaussian LPF D0=80 | 27.15 | +0.16 dB |
| gaussian 30 | gaussian 3x3 | 25.19 | butterworth LPF D0=80 | 25.17 | +0.02 dB |
| salt-pepper 2% | median 3x3 | 29.98 | gaussian LPF D0=80 | 26.81 | +3.17 dB |
| salt-pepper 5% | median 3x3 | 29.54 | butterworth LPF D0=80 | 24.34 | +5.20 dB |
| salt-pepper 10% | median 3x3 | 28.56 | gaussian LPF D0=40 | 22.53 | +6.04 dB |

![PSNR](figures/rest_01_psnr.png)

![Cutoff](figures/rest_02_cutoff.png)

![Spectra](figures/rest_03_spectra.png)
