# Week 11 - enhancement ablation (development split)

Generated: 2026-12-18T15:47:55+02:00  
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

## Notes

- Mean enhancement time per image (ms): gaussian 3x3 4.5, median 3x3 11.3, contrast stretch 1.3, stretch + gaussian 3x3 5.6, histogram equalization 1.0, laplacian sharpen 5.4, gradient sharpen 10.0, gaussian 3x3 + laplacian 9.3.
- The Week-10 baselines threshold raw intensity and keep the largest component, so they mostly select road, sky or car body; their IoU stays near 0.05 and is a weak test of enhancement.
- `proxy_a` is a gradient pipeline built from merged modules only: |Sobel gx| -> Otsu -> morphology (`src.morphology`, configuration from `src.morphology_study`). It has no smoothing of its own, so the variant 'none' is Pipeline A without enhancement. It stands in for Pipeline A until `src.pipeline.pipeline_a` exists; the same command then adds the real pipeline here and to the log without other changes.

- Sharpening uses the default strengths: Laplacian `g = f - lap(f)`, gradient `g = f + 0.25 |grad f|`.

![Ablation](figures/enh_05_ablation_iou.png)

![Sharpening](figures/enh_06_sharpening.png)
