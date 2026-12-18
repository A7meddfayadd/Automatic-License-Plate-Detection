# Week 11 - enhancement ablation (development split)

Generated: 2026-12-18T17:17:30+02:00  
Development scenes: 209; test split not read.  
Metric: box IoU of the predicted plate against the best reference box; hit rate at IoU >= 0.5.  
Command: `python -m src.enhancement_ablation`

Each cell is mean IoU (hit rate); the change against no enhancement is in brackets. Only the enhancement variant changes inside a column.

## Pipeline: trivial

| Variant | clean | gaussian sigma=20 | salt-and-pepper 5% |
|---|---:|---:|---:|
| none | 0.0579 (0.033) | 0.0553 (0.033) | 0.0543 (0.029) |
| gaussian 3x3 | 0.0542 (0.029) [-0.0037] | 0.0567 (0.038) [+0.0014] | 0.0548 (0.033) [+0.0006] |
| median 3x3 | 0.0556 (0.029) [-0.0023] | 0.0562 (0.033) [+0.0008] | 0.0551 (0.029) [+0.0008] |
| contrast stretch | 0.0500 (0.024) [-0.0079] | 0.0535 (0.029) [-0.0018] | 0.0543 (0.029) [+0.0000] |
| stretch + gaussian 3x3 | 0.0496 (0.024) [-0.0083] | 0.0517 (0.029) [-0.0037] | 0.0548 (0.033) [+0.0006] |
| histogram equalization | 0.0458 (0.014) [-0.0121] | 0.0427 (0.010) [-0.0126] | 0.0393 (0.010) [-0.0150] |
| laplacian sharpen | 0.0605 (0.038) [+0.0026] | 0.0505 (0.024) [-0.0048] | 0.0564 (0.029) [+0.0021] |
| gradient sharpen | 0.0536 (0.024) [-0.0043] | 0.0537 (0.024) [-0.0016] | 0.0520 (0.024) [-0.0023] |
| gaussian 3x3 + laplacian | 0.0605 (0.038) [+0.0025] | 0.0574 (0.038) [+0.0021] | 0.0572 (0.038) [+0.0029] |

## Pipeline: simple

| Variant | clean | gaussian sigma=20 | salt-and-pepper 5% |
|---|---:|---:|---:|
| none | 0.0523 (0.029) | 0.0532 (0.029) | 0.0524 (0.033) |
| gaussian 3x3 | 0.0539 (0.029) [+0.0016] | 0.0474 (0.024) [-0.0058] | 0.0463 (0.024) [-0.0061] |
| median 3x3 | 0.0533 (0.029) [+0.0010] | 0.0480 (0.024) [-0.0051] | 0.0533 (0.029) [+0.0009] |
| contrast stretch | 0.0523 (0.029) [-0.0001] | 0.0483 (0.024) [-0.0049] | 0.0524 (0.033) [+0.0000] |
| stretch + gaussian 3x3 | 0.0539 (0.029) [+0.0016] | 0.0481 (0.024) [-0.0051] | 0.0463 (0.024) [-0.0061] |
| histogram equalization | 0.0430 (0.014) [-0.0093] | 0.0470 (0.029) [-0.0061] | 0.0434 (0.014) [-0.0089] |
| laplacian sharpen | 0.0497 (0.029) [-0.0026] | 0.0223 (0.010) [-0.0309] | 0.0521 (0.033) [-0.0003] |
| gradient sharpen | 0.0478 (0.019) [-0.0045] | 0.0456 (0.019) [-0.0075] | 0.0460 (0.019) [-0.0064] |
| gaussian 3x3 + laplacian | 0.0532 (0.029) [+0.0009] | 0.0566 (0.033) [+0.0035] | 0.0529 (0.033) [+0.0005] |

## Pipeline: proxy_a

| Variant | clean | gaussian sigma=20 | salt-and-pepper 5% |
|---|---:|---:|---:|
| none | 0.2010 (0.230) | 0.1131 (0.129) | 0.0002 (0.000) |
| gaussian 3x3 | 0.2445 (0.268) [+0.0435] | 0.2132 (0.239) [+0.1000] | 0.0041 (0.000) [+0.0039] |
| median 3x3 | 0.1970 (0.225) [-0.0040] | 0.1971 (0.230) [+0.0840] | 0.2060 (0.239) [+0.2058] |
| contrast stretch | 0.1907 (0.220) [-0.0103] | 0.1111 (0.124) [-0.0021] | 0.0002 (0.000) [+0.0000] |
| stretch + gaussian 3x3 | 0.2394 (0.263) [+0.0384] | 0.2122 (0.234) [+0.0990] | 0.0041 (0.000) [+0.0039] |
| histogram equalization | 0.1606 (0.172) [-0.0404] | 0.0483 (0.053) [-0.0649] | 0.0005 (0.000) [+0.0004] |
| laplacian sharpen | 0.1960 (0.225) [-0.0050] | 0.0000 (0.000) [-0.1131] | 0.0417 (0.024) [+0.0415] |
| gradient sharpen | 0.1742 (0.191) [-0.0268] | 0.0824 (0.077) [-0.0307] | 0.0096 (0.010) [+0.0094] |
| gaussian 3x3 + laplacian | 0.1837 (0.206) [-0.0172] | 0.1043 (0.110) [-0.0088] | 0.0004 (0.000) [+0.0003] |

## Pipeline: pipeline_a

| Variant | clean | gaussian sigma=20 | salt-and-pepper 5% |
|---|---:|---:|---:|
| none | 0.0905 (0.072) | 0.0786 (0.062) | 0.0001 (0.000) |
| gaussian 3x3 | 0.0714 (0.048) [-0.0191] | 0.0668 (0.043) [-0.0118] | 0.0113 (0.005) [+0.0112] |
| median 3x3 | 0.0710 (0.053) [-0.0195] | 0.0878 (0.077) [+0.0092] | 0.0757 (0.057) [+0.0756] |
| contrast stretch | 0.0869 (0.067) [-0.0036] | 0.0785 (0.067) [-0.0001] | 0.0001 (0.000) [+0.0000] |
| stretch + gaussian 3x3 | 0.0704 (0.048) [-0.0201] | 0.0687 (0.048) [-0.0099] | 0.0113 (0.005) [+0.0112] |
| histogram equalization | 0.0662 (0.033) [-0.0243] | 0.0322 (0.019) [-0.0464] | 0.0000 (0.000) [-0.0000] |
| laplacian sharpen | 0.0752 (0.053) [-0.0153] | 0.0001 (0.000) [-0.0785] | 0.0161 (0.010) [+0.0160] |
| gradient sharpen | 0.0849 (0.072) [-0.0056] | 0.0692 (0.043) [-0.0094] | 0.0011 (0.000) [+0.0010] |
| gaussian 3x3 + laplacian | 0.0784 (0.057) [-0.0121] | 0.0660 (0.048) [-0.0126] | 0.0000 (0.000) [-0.0000] |

## Pipeline: pipeline_b

| Variant | clean | gaussian sigma=20 | salt-and-pepper 5% |
|---|---:|---:|---:|
| none | 0.2199 (0.239) | 0.2063 (0.239) | 0.0099 (0.005) |
| gaussian 3x3 | 0.2068 (0.225) [-0.0131] | 0.2194 (0.239) [+0.0131] | 0.0771 (0.077) [+0.0673] |
| median 3x3 | 0.2142 (0.215) [-0.0057] | 0.1890 (0.201) [-0.0172] | 0.2100 (0.206) [+0.2001] |
| contrast stretch | 0.2123 (0.230) [-0.0075] | 0.1954 (0.220) [-0.0109] | 0.0099 (0.005) [+0.0000] |
| stretch + gaussian 3x3 | 0.2164 (0.234) [-0.0035] | 0.2121 (0.230) [+0.0059] | 0.0771 (0.077) [+0.0673] |
| histogram equalization | 0.1683 (0.187) [-0.0516] | 0.1110 (0.100) [-0.0953] | 0.0324 (0.024) [+0.0226] |
| laplacian sharpen | 0.1758 (0.206) [-0.0440] | 0.0175 (0.014) [-0.1888] | 0.1257 (0.134) [+0.1158] |
| gradient sharpen | 0.1483 (0.158) [-0.0715] | 0.1208 (0.105) [-0.0855] | 0.0540 (0.033) [+0.0441] |
| gaussian 3x3 + laplacian | 0.2095 (0.239) [-0.0104] | 0.1843 (0.225) [-0.0220] | 0.0054 (0.005) [-0.0045] |

## Pipeline: pipeline_c

| Variant | clean | gaussian sigma=20 | salt-and-pepper 5% |
|---|---:|---:|---:|
| none | 0.0769 (0.057) | 0.0601 (0.038) | 0.0118 (0.010) |
| gaussian 3x3 | 0.0756 (0.053) [-0.0012] | 0.0692 (0.033) [+0.0092] | 0.0118 (0.005) [+0.0000] |
| median 3x3 | 0.0846 (0.072) [+0.0078] | 0.0626 (0.029) [+0.0025] | 0.0746 (0.057) [+0.0629] |
| contrast stretch | 0.0742 (0.053) [-0.0026] | 0.0572 (0.038) [-0.0029] | 0.0118 (0.010) [+0.0000] |
| stretch + gaussian 3x3 | 0.0774 (0.057) [+0.0006] | 0.0678 (0.033) [+0.0077] | 0.0118 (0.005) [+0.0000] |
| histogram equalization | 0.0636 (0.043) [-0.0133] | 0.0310 (0.014) [-0.0291] | 0.0073 (0.005) [-0.0045] |
| laplacian sharpen | 0.0653 (0.043) [-0.0116] | 0.0015 (0.000) [-0.0585] | 0.0433 (0.024) [+0.0316] |
| gradient sharpen | 0.0751 (0.048) [-0.0018] | 0.0515 (0.019) [-0.0085] | 0.0209 (0.014) [+0.0092] |
| gaussian 3x3 + laplacian | 0.0725 (0.053) [-0.0044] | 0.0390 (0.024) [-0.0210] | 0.0012 (0.000) [-0.0106] |

## Pipeline: final

| Variant | clean | gaussian sigma=20 | salt-and-pepper 5% |
|---|---:|---:|---:|
| none | 0.4019 (0.459) | 0.3576 (0.402) | 0.3732 (0.392) |
| gaussian 3x3 | 0.3768 (0.435) [-0.0251] | 0.3554 (0.392) [-0.0022] | 0.1383 (0.148) [-0.2349] |
| median 3x3 | 0.3615 (0.388) [-0.0404] | 0.3596 (0.392) [+0.0020] | 0.3732 (0.392) [+0.0000] |
| contrast stretch | 0.4046 (0.464) [+0.0027] | 0.3488 (0.397) [-0.0088] | 0.3732 (0.392) [+0.0000] |
| stretch + gaussian 3x3 | 0.3720 (0.411) [-0.0299] | 0.3550 (0.392) [-0.0026] | 0.1383 (0.148) [-0.2349] |
| histogram equalization | 0.3415 (0.378) [-0.0604] | 0.2868 (0.325) [-0.0708] | 0.3015 (0.321) [-0.0717] |
| laplacian sharpen | 0.3688 (0.416) [-0.0331] | 0.1050 (0.100) [-0.2526] | 0.3329 (0.388) [-0.0404] |
| gradient sharpen | 0.3183 (0.359) [-0.0836] | 0.2812 (0.287) [-0.0765] | 0.0495 (0.043) [-0.3237] |
| gaussian 3x3 + laplacian | 0.3984 (0.478) [-0.0035] | 0.3387 (0.397) [-0.0189] | 0.3486 (0.378) [-0.0247] |

## Summary

- trivial, clean: without enhancement 0.0579; best variant laplacian sharpen 0.0605 (+0.0026; 47 images better, 71 worse).
- trivial, gaussian sigma=20: without enhancement 0.0553; best variant gaussian 3x3 + laplacian 0.0574 (+0.0021; 48 images better, 49 worse).
- trivial, salt-and-pepper 5%: without enhancement 0.0543; best variant gaussian 3x3 + laplacian 0.0572 (+0.0029; 34 images better, 70 worse).
- simple, clean: without enhancement 0.0523; best variant stretch + gaussian 3x3 0.0539 (+0.0016; 39 images better, 47 worse).
- simple, gaussian sigma=20: without enhancement 0.0532; best variant gaussian 3x3 + laplacian 0.0566 (+0.0035; 33 images better, 52 worse).
- simple, salt-and-pepper 5%: without enhancement 0.0524; best variant median 3x3 0.0533 (+0.0009; 49 images better, 63 worse).
- proxy_a, clean: without enhancement 0.2010; best variant gaussian 3x3 0.2445 (+0.0435; 58 images better, 47 worse).
- proxy_a, gaussian sigma=20: without enhancement 0.1131; best variant gaussian 3x3 0.2132 (+0.1000; 71 images better, 30 worse).
- proxy_a, salt-and-pepper 5%: without enhancement 0.0002; best variant median 3x3 0.2060 (+0.2058; 85 images better, 3 worse).
- pipeline_a, clean: without enhancement 0.0905; best variant contrast stretch 0.0869 (-0.0036; 15 images better, 28 worse).
- pipeline_a, gaussian sigma=20: without enhancement 0.0786; best variant median 3x3 0.0878 (+0.0092; 82 images better, 48 worse).
- pipeline_a, salt-and-pepper 5%: without enhancement 0.0001; best variant median 3x3 0.0757 (+0.0756; 101 images better, 1 worse).
- pipeline_b, clean: without enhancement 0.2199; best variant stretch + gaussian 3x3 0.2164 (-0.0035; 44 images better, 65 worse).
- pipeline_b, gaussian sigma=20: without enhancement 0.2063; best variant gaussian 3x3 0.2194 (+0.0131; 53 images better, 59 worse).
- pipeline_b, salt-and-pepper 5%: without enhancement 0.0099; best variant median 3x3 0.2100 (+0.2001; 96 images better, 9 worse).
- pipeline_c, clean: without enhancement 0.0769; best variant median 3x3 0.0846 (+0.0078; 64 images better, 51 worse).
- pipeline_c, gaussian sigma=20: without enhancement 0.0601; best variant gaussian 3x3 0.0692 (+0.0092; 74 images better, 31 worse).
- pipeline_c, salt-and-pepper 5%: without enhancement 0.0118; best variant median 3x3 0.0746 (+0.0629; 130 images better, 6 worse).
- final, clean: without enhancement 0.4019; best variant contrast stretch 0.4046 (+0.0027; 19 images better, 14 worse).
- final, gaussian sigma=20: without enhancement 0.3576; best variant median 3x3 0.3596 (+0.0020; 75 images better, 69 worse).
- final, salt-and-pepper 5%: without enhancement 0.3732; best variant median 3x3 0.3732 (+0.0000; 0 images better, 0 worse).

## Notes

- Mean enhancement time per image (ms): gaussian 3x3 24.8, median 3x3 35.4, contrast stretch 3.9, stretch + gaussian 3x3 29.6, histogram equalization 3.6, laplacian sharpen 29.5, gradient sharpen 55.3, gaussian 3x3 + laplacian 53.1.
- The Week-10 baselines threshold raw intensity and keep the largest component, so they mostly select road, sky or car body; their IoU stays near 0.05 and is a weak test of enhancement.
- `proxy_a` is the Week-11 stand-in for Pipeline A: |Sobel gx| -> Otsu -> morphology, no smoothing of its own.
- Pipelines A, B and C return several boxes; here, as everywhere, the first one is scored. Pipelines B, C and `final` contain a Gaussian 3x3 filter, so a variant is applied in addition to it.
- Sharpening uses the default strengths: Laplacian `g = f - lap(f)`, gradient `g = f + 0.25 |grad f|`.

![Ablation](figures/enh_05_ablation_iou.png)

![Sharpening](figures/enh_06_sharpening.png)
