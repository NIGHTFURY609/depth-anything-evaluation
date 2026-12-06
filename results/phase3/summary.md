# Phase 3 runs (val 00001 only)

Val AbsRel at each run's best epoch, median alignment, official GT. `absrel_all` selects;
the rest are logged only. `conf_floor` is the share of valid pixels with confidence below 1.05.

| run | status | best_epoch | epochs_run | hours | absrel_all | absrel_grass | absrel_vegetation | absrel_edge_depth | absrel_grass_far | conf_floor | conf_median |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| zero-shot DA3-S (epoch 0) | - | - | - | - | 0.1131 | 0.0755 | 0.1154 | 0.3726 | 0.2971 | 0.2213 | 1.7872 |
| head_ld0.1_s0 | early | 6 | 9 | 0.78 | 0.0687 | 0.0436 | 0.0703 | 0.2563 | 0.1151 | 0.0 | 47.926 |
| lora_lr1e-04_ld0.5_s0 | early | 11 | 14 | 1.5 | 0.0627 | 0.0396 | 0.0637 | 0.2263 | 0.102 | 0.0003 | 46.5994 |
| lora_lr2e-04_ld0.1_s0 | early | 7 | 10 | 1.05 | 0.0614 | 0.0396 | 0.0625 | 0.2273 | 0.1014 | 0.0 | 51.8467 |
| lora_lr2e-04_ld0.1_s1 | early | 3 | 6 | 0.68 | 0.0633 | 0.0404 | 0.0646 | 0.2287 | 0.1021 | 0.0002 | 35.3236 |
| lora_lr2e-04_ld0.1_s2 | early | 2 | 5 | 0.56 | 0.0628 | 0.0407 | 0.0642 | 0.2319 | 0.1098 | 0.0002 | 40.5628 |
| lora_lr2e-04_ld0.5_s0 | early | 5 | 8 | 0.87 | 0.0623 | 0.0384 | 0.0637 | 0.2319 | 0.0939 | 0.0002 | 43.483 |
| lora_lr2e-04_ld0.5_s0_aborted-pinned | unfinished | 4 | 4 | 0.48 | 0.0638 | 0.0389 | 0.0652 | 0.2511 | 0.0974 | 0.0006 | 42.5549 |
| lora_lr2e-04_ld0_s0 | early | 8 | 11 | 1.18 | 0.0613 | 0.0397 | 0.0623 | 0.2329 | 0.1039 | 0.0 | 46.8514 |
| lora_lr2e-04_ld1_s0 | early | 7 | 10 | 1.14 | 0.0645 | 0.0392 | 0.0661 | 0.2589 | 0.0918 | 0.0005 | 52.5774 |
| lora_lr5e-05_ld0.5_s0 | early | 11 | 14 | 1.42 | 0.0633 | 0.0402 | 0.0646 | 0.2408 | 0.1026 | 0.0002 | 44.7951 |

## Selections

- **S1**: lora_lr2e-04_ld0.5_s0 (candidates: lora_lr5e-05_ld0.5_s0 0.0633, lora_lr1e-04_ld0.5_s0 0.0627, lora_lr2e-04_ld0.5_s0 0.0623)
- **S2**: lora_lr2e-04_ld0.1_s0 (candidates: lora_lr2e-04_ld0.1_s0 0.0614, lora_lr2e-04_ld0.5_s0 0.0623, lora_lr2e-04_ld1_s0 0.0645)

Total training time: 9.7 h over 10 runs.
