# Week 11 - enhancement ablation (development split)

Generated: 2026-12-10T23:15:56+02:00  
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

## Pipeline: simple

| Variant | clean | gaussian sigma=20 | salt-and-pepper 5% |
|---|---:|---:|---:|
| none | 0.0523 (0.029) | 0.0532 (0.029) | 0.0524 (0.033) |
| gaussian 3x3 | 0.0539 (0.029) [+0.0016] | 0.0474 (0.024) [-0.0058] | 0.0463 (0.024) [-0.0061] |
| median 3x3 | 0.0533 (0.029) [+0.0010] | 0.0480 (0.024) [-0.0051] | 0.0533 (0.029) [+0.0009] |
| contrast stretch | 0.0523 (0.029) [-0.0001] | 0.0483 (0.024) [-0.0049] | 0.0524 (0.033) [+0.0000] |
| stretch + gaussian 3x3 | 0.0539 (0.029) [+0.0016] | 0.0481 (0.024) [-0.0051] | 0.0463 (0.024) [-0.0061] |
| histogram equalization | 0.0430 (0.014) [-0.0093] | 0.0470 (0.029) [-0.0061] | 0.0434 (0.014) [-0.0089] |

## Pipeline: proxy_a

| Variant | clean | gaussian sigma=20 | salt-and-pepper 5% |
|---|---:|---:|---:|
| none | 0.2010 (0.230) | 0.1131 (0.129) | 0.0002 (0.000) |
| gaussian 3x3 | 0.2445 (0.268) [+0.0435] | 0.2132 (0.239) [+0.1000] | 0.0041 (0.000) [+0.0039] |
| median 3x3 | 0.1970 (0.225) [-0.0040] | 0.1971 (0.230) [+0.0840] | 0.2060 (0.239) [+0.2058] |
| contrast stretch | 0.1907 (0.220) [-0.0103] | 0.1111 (0.124) [-0.0021] | 0.0002 (0.000) [+0.0000] |
| stretch + gaussian 3x3 | 0.2394 (0.263) [+0.0384] | 0.2122 (0.234) [+0.0990] | 0.0041 (0.000) [+0.0039] |
| histogram equalization | 0.1606 (0.172) [-0.0404] | 0.0483 (0.053) [-0.0649] | 0.0005 (0.000) [+0.0004] |

## Summary

- trivial, clean: without enhancement 0.0579; best variant median 3x3 0.0556 (-0.0023; 55 images better, 37 worse).
- trivial, gaussian sigma=20: without enhancement 0.0553; best variant gaussian 3x3 0.0567 (+0.0014; 78 images better, 32 worse).
- trivial, salt-and-pepper 5%: without enhancement 0.0543; best variant median 3x3 0.0551 (+0.0008; 73 images better, 31 worse).
- simple, clean: without enhancement 0.0523; best variant stretch + gaussian 3x3 0.0539 (+0.0016; 39 images better, 47 worse).
- simple, gaussian sigma=20: without enhancement 0.0532; best variant contrast stretch 0.0483 (-0.0049; 5 images better, 13 worse).
- simple, salt-and-pepper 5%: without enhancement 0.0524; best variant median 3x3 0.0533 (+0.0009; 49 images better, 63 worse).
- proxy_a, clean: without enhancement 0.2010; best variant gaussian 3x3 0.2445 (+0.0435; 58 images better, 47 worse).
- proxy_a, gaussian sigma=20: without enhancement 0.1131; best variant gaussian 3x3 0.2132 (+0.1000; 71 images better, 30 worse).
- proxy_a, salt-and-pepper 5%: without enhancement 0.0002; best variant median 3x3 0.2060 (+0.2058; 85 images better, 3 worse).

## Notes

- Mean enhancement time per image (ms): gaussian 3x3 13.2, median 3x3 31.2, contrast stretch 3.6, stretch + gaussian 3x3 16.6, histogram equalization 2.5.
- The Week-10 baselines threshold raw intensity and keep the largest component, so they mostly select road, sky or car body; their IoU stays near 0.05 and is a weak test of enhancement.
- `proxy_a` is a gradient pipeline built from merged modules only: |Sobel gx| -> Otsu -> morphology (`src.morphology`, configuration from `src.morphology_study`). It has no smoothing of its own, so the variant 'none' is Pipeline A without enhancement. It stands in for Pipeline A until `src.pipeline.pipeline_a` exists; the same command then adds the real pipeline here and to the log without other changes.

![Ablation](figures/enh_05_ablation_iou.png)
