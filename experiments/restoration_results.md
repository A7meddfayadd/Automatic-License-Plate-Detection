# Week 12 - restoration and frequency-domain study (development split)

Generated: 2026-12-19T01:25:06+02:00  
Development scenes: 209; test split not read.  
Command: `python -m src.restoration_study`  
Metric: PSNR (dB) and MSE between the clean and the restored image (`src.metrics`), mean over the scenes.

## Mean PSNR (dB)

| Filter | gaussian 10 | gaussian 20 | gaussian 30 | salt-pepper 2% | salt-pepper 5% | salt-pepper 10% | speckle 0.1 | speckle 0.2 | poisson 1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| none | 28.36 | 22.52 | 19.19 | 21.78 | 17.79 | 14.77 | 26.58 | 20.85 | 28.12 |
| mean 3x3 | 27.64 | 26.32 | 24.84 | 26.14 | 24.16 | 21.93 | 27.24 | 25.36 | 27.58 |
| gaussian 3x3 | 29.55 | 27.30 | 25.19 | 27.00 | 24.26 | 21.61 | 28.88 | 26.01 | 29.45 |
| median 3x3 | 28.62 | 26.33 | 24.30 | 29.98 | 29.54 | 28.56 | 28.00 | 25.23 | 28.53 |
| max 3x3 | 18.13 | 15.72 | 13.58 | 13.51 | 10.52 | 8.20 | 17.61 | 15.28 | 17.99 |
| min 3x3 | 18.24 | 15.91 | 13.94 | 14.96 | 12.24 | 10.05 | 17.69 | 14.55 | 18.23 |
| midpoint 3x3 | 25.14 | 23.91 | 22.32 | 18.19 | 15.23 | 13.19 | 24.63 | 22.56 | 25.02 |
| alpha-trimmed 3x3 d=2 | 28.58 | 26.76 | 25.00 | 29.37 | 28.80 | 27.38 | 28.09 | 25.78 | 28.51 |
| ideal LPF D0=20 | 20.39 | 20.34 | 20.24 | 20.35 | 20.22 | 19.87 | 20.37 | 20.22 | 20.39 |
| ideal LPF D0=40 | 23.45 | 23.19 | 22.80 | 23.19 | 22.64 | 21.66 | 23.36 | 22.88 | 23.43 |
| ideal LPF D0=80 | 27.52 | 25.81 | 24.08 | 25.60 | 23.31 | 20.95 | 27.06 | 24.82 | 27.45 |
| ideal LPF D0=120 | 29.49 | 25.55 | 22.73 | 25.03 | 21.55 | 18.68 | 28.38 | 24.07 | 29.34 |
| butterworth LPF D0=20 | 21.21 | 21.14 | 20.99 | 21.14 | 20.93 | 20.46 | 21.17 | 20.96 | 21.21 |
| butterworth LPF D0=40 | 24.52 | 24.22 | 23.75 | 24.21 | 23.54 | 22.40 | 24.40 | 23.81 | 24.50 |
| butterworth LPF D0=80 | 28.89 | 27.03 | 25.17 | 26.78 | 24.34 | 21.84 | 28.36 | 25.91 | 28.82 |
| butterworth LPF D0=120 | 30.76 | 26.74 | 23.87 | 26.21 | 22.67 | 19.73 | 29.59 | 25.17 | 30.61 |
| gaussian LPF D0=20 | 21.81 | 21.70 | 21.50 | 21.70 | 21.41 | 20.82 | 21.75 | 21.48 | 21.80 |
| gaussian LPF D0=40 | 25.32 | 24.88 | 24.24 | 24.84 | 23.93 | 22.53 | 25.16 | 24.36 | 25.29 |
| gaussian LPF D0=80 | 29.59 | 27.15 | 24.94 | 26.81 | 23.97 | 21.29 | 28.88 | 25.85 | 29.49 |
| gaussian LPF D0=120 | 30.81 | 26.38 | 23.38 | 25.81 | 22.13 | 19.15 | 29.50 | 24.76 | 30.64 |

## Mean MSE

| Filter | gaussian 10 | gaussian 20 | gaussian 30 | salt-pepper 2% | salt-pepper 5% | salt-pepper 10% | speckle 0.1 | speckle 0.2 | poisson 1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| none | 95 | 365 | 786 | 433 | 1086 | 2174 | 150 | 560 | 102 |
| mean 3x3 | 133 | 169 | 227 | 175 | 263 | 428 | 143 | 208 | 134 |
| gaussian 3x3 | 83 | 128 | 202 | 137 | 250 | 455 | 95 | 174 | 84 |
| median 3x3 | 106 | 164 | 251 | 87 | 94 | 113 | 119 | 209 | 108 |
| max 3x3 | 1075 | 1791 | 2893 | 2984 | 5951 | 10155 | 1206 | 2002 | 1110 |
| min 3x3 | 1047 | 1714 | 2663 | 2185 | 4111 | 6845 | 1183 | 2399 | 1050 |
| midpoint 3x3 | 231 | 290 | 403 | 998 | 1965 | 3156 | 256 | 399 | 236 |
| alpha-trimmed 3x3 d=2 | 108 | 151 | 217 | 96 | 106 | 138 | 118 | 186 | 109 |
| ideal LPF D0=20 | 653 | 661 | 675 | 658 | 677 | 726 | 657 | 678 | 654 |
| ideal LPF D0=40 | 330 | 346 | 374 | 346 | 386 | 471 | 335 | 370 | 331 |
| ideal LPF D0=80 | 132 | 183 | 265 | 192 | 315 | 538 | 144 | 231 | 134 |
| ideal LPF D0=120 | 79 | 187 | 355 | 211 | 469 | 911 | 102 | 271 | 82 |
| butterworth LPF D0=20 | 542 | 552 | 569 | 551 | 575 | 633 | 547 | 573 | 543 |
| butterworth LPF D0=40 | 259 | 275 | 301 | 275 | 314 | 398 | 265 | 300 | 260 |
| butterworth LPF D0=80 | 96 | 138 | 205 | 146 | 248 | 437 | 107 | 180 | 98 |
| butterworth LPF D0=120 | 59 | 141 | 272 | 160 | 361 | 712 | 77 | 210 | 61 |
| gaussian LPF D0=20 | 474 | 486 | 506 | 485 | 514 | 582 | 480 | 509 | 475 |
| gaussian LPF D0=40 | 217 | 236 | 268 | 237 | 285 | 383 | 224 | 264 | 218 |
| gaussian LPF D0=80 | 80 | 132 | 214 | 142 | 268 | 496 | 93 | 181 | 82 |
| gaussian LPF D0=120 | 56 | 152 | 303 | 174 | 407 | 810 | 78 | 230 | 59 |

## Best filter per condition

| Noise | Best spatial | PSNR | Best frequency | PSNR | Spatial advantage |
|---|---|---:|---|---:|---:|
| gaussian 10 | gaussian 3x3 | 29.55 | gaussian LPF D0=120 | 30.81 | -1.26 dB |
| gaussian 20 | gaussian 3x3 | 27.30 | gaussian LPF D0=80 | 27.15 | +0.16 dB |
| gaussian 30 | gaussian 3x3 | 25.19 | butterworth LPF D0=80 | 25.17 | +0.02 dB |
| salt-pepper 2% | median 3x3 | 29.98 | gaussian LPF D0=80 | 26.81 | +3.17 dB |
| salt-pepper 5% | median 3x3 | 29.54 | butterworth LPF D0=80 | 24.34 | +5.20 dB |
| salt-pepper 10% | median 3x3 | 28.56 | gaussian LPF D0=40 | 22.53 | +6.04 dB |
| speckle 0.1 | gaussian 3x3 | 28.88 | butterworth LPF D0=120 | 29.59 | -0.71 dB |
| speckle 0.2 | gaussian 3x3 | 26.01 | butterworth LPF D0=80 | 25.91 | +0.11 dB |
| poisson 1 | gaussian 3x3 | 29.45 | gaussian LPF D0=120 | 30.64 | -1.18 dB |

![PSNR](figures/rest_01_psnr.png)

![Cutoff](figures/rest_02_cutoff.png)

![Spectra](figures/rest_03_spectra.png)
