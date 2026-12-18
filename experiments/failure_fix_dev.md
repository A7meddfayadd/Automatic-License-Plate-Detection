# Week 13 - proposed fix for fragmented plates (development split)

Generated: 2026-12-18T17:19:20+02:00  
Command: `python -m src.failure_final --split dev`  
Two blobs of one text row, at most `join_gap` box heights apart, also form a candidate. 0 is the saved configuration.

| join_gap | Mean IoU | Hit@0.5 | Scenes better | Scenes worse |
|---:|---:|---:|---:|---:|
| 0 | 0.4019 | 0.459 | 0 | 0 |
| 0.5 | 0.3988 | 0.450 | 11 | 8 |
| 1 | 0.3929 | 0.464 | 18 | 19 |
| 1.5 | 0.3772 | 0.445 | 16 | 25 |
