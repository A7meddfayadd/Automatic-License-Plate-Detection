# Week 11 - Segmentation study v2 (development split)

Generated: 2026-12-18T16:45:23+02:00  
Command: `python -m src.segmentation_study`  
Code revision: 3e0aa48+uncommitted changes  
Python 3.14.7, NumPy 2.5.5, OpenCV 5.1.0  
Seed 42; bootstrap 2000 resamples of the dev images (same resampled indices for every variant), percentile 95% intervals.

## Test split

- Split file: `dev_test.json` (sha256 `2cafe325b5b9fcb3`), seed 42.
- Dev scenes loaded: 209; images read: 209, all of them dev scenes.
- Test scenes in the split: 90; test images read, listed, hashed or scored: **0** (the loader builds samples from the dev names only and the pixel reader refuses any other name).

## Fixed settings

- Grayscale from `data.load_image(..., color=False)`; same 209 scenes, same order.
- Morphology pinned: close 15x3, open 3x3, max_area 20000 (0 = no limit only in the Block-A cells that test the limit); plate-shaped candidates: area >= 200, aspect 1.5-6 (`morphology.candidate_boxes` defaults).
- Smoothing where applied: `enhancement.gaussian_filter(gray, 3)`.
- Every edge map is scaled to 0-255 by its own peak (rounded).
- Score: `metrics.best_box_iou`; hit rate at IoU >= 0.5; std is the population std (as in `evaluate.py`). `ms/image` = smoothing + edge map + threshold + morphology.
- Reference variant: `A-GX-G3-OTSU-MA20000` (|gx|, Gaussian 3x3, Otsu, max_area 20000). `*` after a paired delta = its 95% interval excludes 0.

## Sanity checks against earlier numbers

| Check | Expected | Observed | Gap | Tolerance | Status |
|---|---:|---:|---:|---:|---|
| Legacy cell reproduces the first study (Sobel magnitude, no smoothing, Otsu, no max_area) | 0.0819 | 0.0819 | +0.0000 | 0.0005 | **OK** |
| Reference variant matches the stand-in score (|gx|, Gaussian 3x3, Otsu, max_area 20000) | 0.2445 | 0.2432 | -0.0013 | 0.0020 | **OK** |
| Stand-in re-measured in this run equals the reference variant | 0.2445 | 0.2432 | -0.0012 | 0.0020 | **OK** |
| Local |gx| scaling equals segmentation.sobel_x_edge_map (images that differ) | 0.0000 | 0.0000 | +0.0000 | 0.0000 | **OK** |
| Number of development scenes | 209.0000 | 209.0000 | +0.0000 | 0.0000 | **OK** |
| Pinned morphology equals the morphology study's chosen configuration | - | - | - | - | **OK** |

- Legacy cell reproduces the first study (Sobel magnitude, no smoothing, Otsu, no max_area): first study reported 0.0819
- Reference variant matches the stand-in score (|gx|, Gaussian 3x3, Otsu, max_area 20000): morphology study reported 0.2445 (it truncates when scaling; this study rounds)
- Stand-in re-measured in this run equals the reference variant: stand-in mean IoU measured now: 0.2445; the two differ in 23 of 209 images. The only difference is scaling the edge map by truncation (stand-in) or by rounding (this study), which shifts some pixels by one gray level and can change Otsu's threshold and the selected box in a few scenes, so a small non-zero gap here is expected and is not by itself a bug
- Local |gx| scaling equals segmentation.sobel_x_edge_map (images that differ): must be 0
- Number of development scenes: frozen split: 209 dev scenes
- Pinned morphology equals the morphology study's chosen configuration: chosen in experiments/morphology_study_dev.csv: close 15x3, open 3x3, max area 20000

No deviations: every check is inside its tolerance.

## Block A - edge map x smoothing x max_area (Otsu)

| Edge map | Smoothing | max_area | Mean IoU [95% CI] | Std | Hit@0.5 | Delta vs reference [95% CI] | ms/image |
|---|---|---:|---|---:|---:|---|---:|
| magnitude | none | none | 0.0819 [0.0592, 0.1055] | 0.1774 | 0.067 | -0.1613 [-0.2073, -0.1183]* | 20.2 |
| magnitude | none | 20000 | 0.1209 [0.0889, 0.1526] | 0.2368 | 0.120 | -0.1223 [-0.1667, -0.0808]* | 19.7 |
| magnitude | gaussian3x3 | none | 0.0666 [0.0464, 0.0889] | 0.1532 | 0.048 | -0.1767 [-0.2235, -0.1333]* | 27.4 |
| magnitude | gaussian3x3 | 20000 | 0.1181 [0.0874, 0.1488] | 0.2291 | 0.105 | -0.1251 [-0.1707, -0.0839]* | 27.7 |
| gx | none | none | 0.1777 [0.1400, 0.2192] | 0.2891 | 0.206 | -0.0655 [-0.1057, -0.0275]* | 13.2 |
| gx | none | 20000 | 0.2028 [0.1624, 0.2464] | 0.3028 | 0.234 | -0.0404 [-0.0751, -0.0077]* | 12.8 |
| gx | gaussian3x3 | none | 0.2185 [0.1759, 0.2614] | 0.3117 | 0.239 | -0.0248 [-0.0464, -0.0070]* | 21.1 |
| gx **(reference)** | gaussian3x3 | 20000 | 0.2432 [0.2003, 0.2887] | 0.3210 | 0.268 | +0.0000 [+0.0000, +0.0000] | 21.0 |
| gy | none | none | 0.0772 [0.0550, 0.1008] | 0.1730 | 0.053 | -0.1661 [-0.2135, -0.1229]* | 18.1 |
| gy | none | 20000 | 0.0931 [0.0682, 0.1213] | 0.1933 | 0.067 | -0.1502 [-0.1992, -0.1047]* | 18.2 |
| gy | gaussian3x3 | none | 0.0589 [0.0396, 0.0788] | 0.1472 | 0.043 | -0.1843 [-0.2312, -0.1417]* | 26.3 |
| gy | gaussian3x3 | 20000 | 0.0750 [0.0542, 0.0985] | 0.1628 | 0.048 | -0.1682 [-0.2144, -0.1243]* | 26.3 |

## Block B - threshold tuning (Gaussian 3x3, max_area 20000)

### Sobel magnitude

| Threshold | Mean IoU [95% CI] | Std | Hit@0.5 | Foreground | No box | Delta vs reference [95% CI] |
|---|---|---:|---:|---:|---:|---|
| Otsu (Block A) | 0.1181 [0.0874, 0.1488] | 0.2291 | 0.105 | 0.138 | 0.038 | -0.1251 [-0.1707, -0.0839]* |
| global T=20 | 0.0327 [0.0156, 0.0521] | 0.1366 | 0.033 | 0.337 | 0.287 | -0.2106 [-0.2572, -0.1654]* |
| global T=30 | 0.0616 [0.0376, 0.0875] | 0.1840 | 0.048 | 0.254 | 0.148 | -0.1816 [-0.2322, -0.1323]* |
| global T=40 | 0.0911 [0.0639, 0.1197] | 0.2113 | 0.091 | 0.199 | 0.115 | -0.1522 [-0.2010, -0.1053]* |
| global T=50 | 0.0954 [0.0679, 0.1241] | 0.2045 | 0.091 | 0.158 | 0.038 | -0.1478 [-0.1950, -0.1016]* |
| global T=60 | 0.1153 [0.0859, 0.1454] | 0.2261 | 0.110 | 0.127 | 0.024 | -0.1279 [-0.1764, -0.0828]* |
| global T=80 | 0.1237 [0.0902, 0.1564] | 0.2467 | 0.144 | 0.084 | 0.019 | -0.1196 [-0.1637, -0.0792]* |
| global T=100 | 0.1529 [0.1187, 0.1885] | 0.2613 | 0.148 | 0.055 | 0.014 | -0.0904 [-0.1390, -0.0434]* |
| global T=120 | 0.1747 [0.1397, 0.2115] | 0.2693 | 0.167 | 0.036 | 0.043 | -0.0685 [-0.1188, -0.0187]* |
| adaptive block=11, C=-20 | 0.1049 [0.0755, 0.1352] | 0.2245 | 0.100 | 0.121 | 0.005 | -0.1383 [-0.1838, -0.0978]* |
| adaptive block=11, C=-10 | 0.0796 [0.0531, 0.1068] | 0.2003 | 0.091 | 0.174 | 0.053 | -0.1636 [-0.2112, -0.1188]* |
| adaptive block=11, C=-5 | 0.0424 [0.0235, 0.0643] | 0.1548 | 0.048 | 0.223 | 0.086 | -0.2008 [-0.2495, -0.1553]* |
| adaptive block=11, C=2 | 0.0000 [0.0000, 0.0000] | 0.0000 | 0.000 | 0.539 | 0.990 | -0.2432 [-0.2887, -0.2003]* |
| adaptive block=31, C=-20 | 0.0941 [0.0665, 0.1241] | 0.2118 | 0.096 | 0.144 | 0.005 | -0.1491 [-0.1931, -0.1084]* |
| adaptive block=31, C=-10 | 0.0740 [0.0487, 0.1000] | 0.1889 | 0.062 | 0.194 | 0.043 | -0.1692 [-0.2182, -0.1216]* |
| adaptive block=31, C=-5 | 0.0507 [0.0292, 0.0741] | 0.1669 | 0.057 | 0.235 | 0.105 | -0.1925 [-0.2423, -0.1433]* |
| adaptive block=31, C=2 | 0.0130 [0.0030, 0.0265] | 0.0864 | 0.014 | 0.422 | 0.656 | -0.2303 [-0.2783, -0.1848]* |
| adaptive block=61, C=-20 | 0.0941 [0.0663, 0.1235] | 0.2118 | 0.091 | 0.153 | 0.005 | -0.1492 [-0.1960, -0.1037]* |
| adaptive block=61, C=-10 | 0.0843 [0.0569, 0.1114] | 0.2050 | 0.077 | 0.202 | 0.062 | -0.1589 [-0.2114, -0.1078]* |
| adaptive block=61, C=-5 | 0.0502 [0.0296, 0.0725] | 0.1585 | 0.043 | 0.239 | 0.115 | -0.1931 [-0.2412, -0.1444]* |
| adaptive block=61, C=2 | 0.0236 [0.0083, 0.0428] | 0.1247 | 0.024 | 0.367 | 0.301 | -0.2196 [-0.2650, -0.1744]* |

### |gx| (vertical edges)

| Threshold | Mean IoU [95% CI] | Std | Hit@0.5 | Foreground | No box | Delta vs reference [95% CI] |
|---|---|---:|---:|---:|---:|---|
| Otsu (Block A) | 0.2432 [0.2003, 0.2887] | 0.3210 | 0.268 | 0.071 | 0.024 | +0.0000 [+0.0000, +0.0000] |
| global T=20 | 0.1734 [0.1358, 0.2124] | 0.2886 | 0.172 | 0.161 | 0.062 | -0.0698 [-0.1212, -0.0198]* |
| global T=30 | 0.2040 [0.1648, 0.2466] | 0.3065 | 0.220 | 0.112 | 0.029 | -0.0392 [-0.0817, +0.0012] |
| global T=40 | 0.2399 [0.1942, 0.2857] | 0.3289 | 0.263 | 0.082 | 0.024 | -0.0034 [-0.0421, +0.0352] |
| global T=50 | 0.2196 [0.1794, 0.2613] | 0.3104 | 0.258 | 0.063 | 0.019 | -0.0236 [-0.0509, +0.0035] |
| global T=60 | 0.2054 [0.1665, 0.2459] | 0.2954 | 0.220 | 0.049 | 0.014 | -0.0378 [-0.0747, -0.0021]* |
| global T=80 | 0.2458 [0.2055, 0.2898] | 0.3117 | 0.268 | 0.030 | 0.014 | +0.0025 [-0.0416, +0.0467] |
| global T=100 | 0.1908 [0.1536, 0.2276] | 0.2709 | 0.187 | 0.019 | 0.067 | -0.0524 [-0.1003, -0.0063]* |
| global T=120 | 0.1289 [0.0995, 0.1602] | 0.2173 | 0.105 | 0.012 | 0.282 | -0.1144 [-0.1611, -0.0699]* |
| adaptive block=11, C=-20 | 0.1709 [0.1334, 0.2083] | 0.2858 | 0.182 | 0.064 | 0.010 | -0.0724 [-0.1095, -0.0357]* |
| adaptive block=11, C=-10 | 0.1844 [0.1490, 0.2203] | 0.2789 | 0.172 | 0.104 | 0.010 | -0.0589 [-0.1022, -0.0171]* |
| adaptive block=11, C=-5 | 0.1313 [0.0977, 0.1651] | 0.2513 | 0.134 | 0.149 | 0.048 | -0.1119 [-0.1569, -0.0666]* |
| adaptive block=11, C=2 | 0.0000 [0.0000, 0.0000] | 0.0000 | 0.000 | 0.630 | 1.000 | -0.2432 [-0.2887, -0.2003]* |
| adaptive block=31, C=-20 | 0.1718 [0.1345, 0.2122] | 0.2856 | 0.177 | 0.079 | 0.010 | -0.0714 [-0.1066, -0.0387]* |
| adaptive block=31, C=-10 | 0.1694 [0.1319, 0.2063] | 0.2806 | 0.163 | 0.119 | 0.005 | -0.0738 [-0.1143, -0.0350]* |
| adaptive block=31, C=-5 | 0.1367 [0.1028, 0.1717] | 0.2555 | 0.124 | 0.159 | 0.014 | -0.1066 [-0.1502, -0.0605]* |
| adaptive block=31, C=2 | 0.0117 [0.0028, 0.0223] | 0.0747 | 0.010 | 0.504 | 0.890 | -0.2316 [-0.2767, -0.1887]* |
| adaptive block=61, C=-20 | 0.1953 [0.1555, 0.2378] | 0.3053 | 0.196 | 0.086 | 0.005 | -0.0479 [-0.0870, -0.0117]* |
| adaptive block=61, C=-10 | 0.1666 [0.1295, 0.2067] | 0.2875 | 0.167 | 0.126 | 0.010 | -0.0766 [-0.1210, -0.0305]* |
| adaptive block=61, C=-5 | 0.1468 [0.1119, 0.1815] | 0.2681 | 0.144 | 0.164 | 0.029 | -0.0965 [-0.1435, -0.0524]* |
| adaptive block=61, C=2 | 0.0715 [0.0457, 0.1014] | 0.2063 | 0.081 | 0.419 | 0.488 | -0.1717 [-0.2181, -0.1274]* |

### |gy| (horizontal edges)

| Threshold | Mean IoU [95% CI] | Std | Hit@0.5 | Foreground | No box | Delta vs reference [95% CI] |
|---|---|---:|---:|---:|---:|---|
| Otsu (Block A) | 0.0750 [0.0542, 0.0985] | 0.1628 | 0.048 | 0.105 | 0.000 | -0.1682 [-0.2144, -0.1243]* |
| global T=20 | 0.0397 [0.0235, 0.0582] | 0.1323 | 0.029 | 0.254 | 0.077 | -0.2036 [-0.2509, -0.1608]* |
| global T=30 | 0.0722 [0.0511, 0.0978] | 0.1676 | 0.038 | 0.185 | 0.029 | -0.1710 [-0.2176, -0.1257]* |
| global T=40 | 0.0788 [0.0585, 0.1017] | 0.1631 | 0.038 | 0.141 | 0.005 | -0.1644 [-0.2107, -0.1195]* |
| global T=50 | 0.0838 [0.0611, 0.1089] | 0.1784 | 0.062 | 0.110 | 0.000 | -0.1594 [-0.2073, -0.1133]* |
| global T=60 | 0.0954 [0.0682, 0.1250] | 0.2074 | 0.086 | 0.087 | 0.000 | -0.1478 [-0.1935, -0.1029]* |
| global T=80 | 0.0976 [0.0700, 0.1268] | 0.2143 | 0.091 | 0.056 | 0.024 | -0.1457 [-0.1940, -0.0983]* |
| global T=100 | 0.0902 [0.0650, 0.1179] | 0.1994 | 0.072 | 0.037 | 0.038 | -0.1530 [-0.1982, -0.1065]* |
| global T=120 | 0.0615 [0.0419, 0.0831] | 0.1553 | 0.048 | 0.024 | 0.172 | -0.1817 [-0.2282, -0.1384]* |
| adaptive block=11, C=-20 | 0.0656 [0.0439, 0.0880] | 0.1648 | 0.048 | 0.101 | 0.000 | -0.1776 [-0.2238, -0.1337]* |
| adaptive block=11, C=-10 | 0.0849 [0.0601, 0.1110] | 0.1839 | 0.062 | 0.152 | 0.000 | -0.1583 [-0.2082, -0.1098]* |
| adaptive block=11, C=-5 | 0.0624 [0.0414, 0.0864] | 0.1660 | 0.048 | 0.202 | 0.029 | -0.1809 [-0.2322, -0.1330]* |
| adaptive block=11, C=2 | 0.0000 [0.0000, 0.0000] | 0.0000 | 0.000 | 0.546 | 0.971 | -0.2432 [-0.2887, -0.2003]* |
| adaptive block=31, C=-20 | 0.0750 [0.0524, 0.1002] | 0.1739 | 0.048 | 0.121 | 0.000 | -0.1682 [-0.2126, -0.1266]* |
| adaptive block=31, C=-10 | 0.0583 [0.0394, 0.0789] | 0.1441 | 0.019 | 0.170 | 0.005 | -0.1849 [-0.2300, -0.1431]* |
| adaptive block=31, C=-5 | 0.0508 [0.0330, 0.0713] | 0.1449 | 0.033 | 0.212 | 0.014 | -0.1924 [-0.2390, -0.1497]* |
| adaptive block=31, C=2 | 0.0187 [0.0081, 0.0324] | 0.0891 | 0.010 | 0.422 | 0.522 | -0.2246 [-0.2723, -0.1778]* |
| adaptive block=61, C=-20 | 0.0731 [0.0508, 0.0976] | 0.1661 | 0.038 | 0.129 | 0.010 | -0.1702 [-0.2141, -0.1284]* |
| adaptive block=61, C=-10 | 0.0595 [0.0417, 0.0790] | 0.1412 | 0.029 | 0.177 | 0.005 | -0.1838 [-0.2290, -0.1397]* |
| adaptive block=61, C=-5 | 0.0486 [0.0323, 0.0675] | 0.1310 | 0.024 | 0.216 | 0.033 | -0.1947 [-0.2405, -0.1513]* |
| adaptive block=61, C=2 | 0.0282 [0.0131, 0.0454] | 0.1213 | 0.024 | 0.362 | 0.225 | -0.2151 [-0.2637, -0.1690]* |

## Ten best variants (all 72)

| Rank | Variant | Mean IoU [95% CI] | Hit@0.5 | Delta vs reference [95% CI] |
|---:|---|---|---:|---|
| 1 | `B-GX-G3-GLOBAL-T80-MA20000` | 0.2458 [0.2055, 0.2898] | 0.268 | +0.0025 [-0.0416, +0.0467] |
| 2 | `A-GX-G3-OTSU-MA20000` | 0.2432 [0.2003, 0.2887] | 0.268 | +0.0000 [+0.0000, +0.0000] |
| 3 | `B-GX-G3-GLOBAL-T40-MA20000` | 0.2399 [0.1942, 0.2857] | 0.263 | -0.0034 [-0.0421, +0.0352] |
| 4 | `B-GX-G3-GLOBAL-T50-MA20000` | 0.2196 [0.1794, 0.2613] | 0.258 | -0.0236 [-0.0509, +0.0035] |
| 5 | `A-GX-G3-OTSU-MANONE` | 0.2185 [0.1759, 0.2614] | 0.239 | -0.0248 [-0.0464, -0.0070]* |
| 6 | `B-GX-G3-GLOBAL-T60-MA20000` | 0.2054 [0.1665, 0.2459] | 0.220 | -0.0378 [-0.0747, -0.0021]* |
| 7 | `B-GX-G3-GLOBAL-T30-MA20000` | 0.2040 [0.1648, 0.2466] | 0.220 | -0.0392 [-0.0817, +0.0012] |
| 8 | `A-GX-RAW-OTSU-MA20000` | 0.2028 [0.1624, 0.2464] | 0.234 | -0.0404 [-0.0751, -0.0077]* |
| 9 | `B-GX-G3-ADAPTIVE-B61-C-20-MA20000` | 0.1953 [0.1555, 0.2378] | 0.196 | -0.0479 [-0.0870, -0.0117]* |
| 10 | `B-GX-G3-GLOBAL-T100-MA20000` | 0.1908 [0.1536, 0.2276] | 0.187 | -0.0524 [-0.1003, -0.0063]* |

## Reading the results

- Best variant on dev: `B-GX-G3-GLOBAL-T80-MA20000` with mean IoU 0.2458 [0.2055, 0.2898].
- Reference variant: mean IoU 0.2432, rank 2 of 72.
- Variants whose paired delta against the reference excludes 0: 0 better, 67 worse (of 71).
- Differences whose interval contains 0 are not distinguishable on 209 images.

## Caveats

- Picking the best of 72 variants on the same 209 development images is optimistic. The only unbiased estimate is the single Week-13 run on the test split, which this study does not touch.
- 72 intervals are reported without a multiple-comparison correction; treat a lone `*` among many as weak evidence.
- The bootstrap resamples images, so duplicate-group label noise (median matched-box IoU 0.825) is not modelled.
- Morphology, plate-shape filters and the selection rule (largest candidate) are shared by all variants; a better selection rule could change the ranking.
- The old first-study files (`segmentation_study_dev.csv`, `segmentation_results.md`, `seg_01/02` figures, `W11-SEG-*` log rows) are left as they were.

## Figures

![Block A](figures/seg2_01_factorial.png)

![Global threshold](figures/seg2_02_global_threshold.png)

![Adaptive grid](figures/seg2_03_adaptive_grid.png)
