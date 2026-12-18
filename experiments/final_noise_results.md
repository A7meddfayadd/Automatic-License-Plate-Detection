# Week 13 - final pipeline under noise, 3 levels x 3 seeds (development split)

Generated: 2026-12-18T17:08:45+02:00  
Development scenes: 209; seeds (42, 43, 44); test split not read.  
Command: `python -m src.final_evaluation noise`  
Each cell: mean IoU of the single returned box, +/- standard deviation over the three noise seeds.

| Pipeline | clean | gaussian 10 | gaussian 20 | gaussian 30 | salt-pepper 2% | salt-pepper 5% | salt-pepper 10% |
|---|---:|---:|---:|---:|---:|---:|---:|
| trivial | 0.0579 | 0.0562 +/- 0.0002 | 0.0561 +/- 0.0011 | 0.0564 +/- 0.0008 | 0.0550 +/- 0.0010 | 0.0551 +/- 0.0011 | 0.0546 +/- 0.0012 |
| simple | 0.0523 | 0.0515 +/- 0.0013 | 0.0513 +/- 0.0020 | 0.0535 +/- 0.0011 | 0.0523 +/- 0.0002 | 0.0540 +/- 0.0010 | 0.0519 +/- 0.0016 |
| pipeline_b | 0.2199 | 0.1953 +/- 0.0049 | 0.1710 +/- 0.0101 | 0.1097 +/- 0.0075 | 0.1112 +/- 0.0056 | 0.0162 +/- 0.0014 | 0.0003 +/- 0.0002 |
| final | 0.4019 | 0.3964 +/- 0.0073 | 0.3596 +/- 0.0045 | 0.2933 +/- 0.0049 | 0.3643 +/- 0.0064 | 0.3663 +/- 0.0048 | 0.3569 +/- 0.0028 |

![Noise](figures/final_02_noise.png)
