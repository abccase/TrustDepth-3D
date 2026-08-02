# Engineering performance, failure cases, and limitations

## Runtime

All configurations use the same fixed 50 frames after five unrecorded warm-ups. Serial FPS is measured as frames divided by summed serial latency; it is not computed as the reciprocal of a rounded mean.

| Variant | Level | Frames | Mean ms | P50 ms | P95 ms | Peak VRAM MiB | Serial FPS |
|---|---:|---:|---:|---:|---:|---:|---:|
| base-l3 | 3 | 50 | 31.858 | 31.748 | 32.623 | 356.781 | 31.389 |
| base-l5 | 5 | 50 | 44.337 | 42.440 | 54.925 | 438.585 | 22.554 |
| base-l7 | 7 | 50 | 48.667 | 48.758 | 49.226 | 503.211 | 20.548 |
| tta-v1 | 5 | 50 | 174.603 | 167.381 | 213.918 | 501.939 | 5.727 |
| tta-v1-feature-cpu | 5 | 50 | 55.719 | 55.340 | 60.029 | 0.000 | 17.947 |
| tta-v1-calibrator-cpu | 5 | 50 | 9.337 | 9.002 | 12.316 | 0.000 | 107.102 |

Relative to base level 5, TTA inference-only overhead is `3.938×`; including measured feature and calibrator CPU time, end-to-end overhead is `5.405×`.

## Failure-case selection

Frames are ranked by `AUSE(proposed) - AUSE(raw)`: three strongest improvements, two nearest ties, and three strongest regressions. The worst ranked frames are retained rather than visually cherry-picked.

| Category | Sequence | Frame | ΔAUSE | Visual diagnostic labels | Panel |
|---|---|---|---:|---|---|
| improvement | freiburg3_walking_xyz | 1341846320.357889891 | -0.103472 | motion blur; depth boundary | [01-improvement-freiburg3_walking_xyz-1341846320.357889891.png](../figures/day27/failure-cases/01-improvement-freiburg3_walking_xyz-1341846320.357889891.png) |
| improvement | freiburg3_walking_xyz | 1341846320.863887072 | -0.080547 | motion blur; depth boundary | [02-improvement-freiburg3_walking_xyz-1341846320.863887072.png](../figures/day27/failure-cases/02-improvement-freiburg3_walking_xyz-1341846320.863887072.png) |
| improvement | freiburg3_walking_xyz | 1341846319.286593914 | -0.075582 | motion blur; depth boundary | [03-improvement-freiburg3_walking_xyz-1341846319.286593914.png](../figures/day27/failure-cases/03-improvement-freiburg3_walking_xyz-1341846319.286593914.png) |
| near_tie | freiburg3_long_office_household | 1341848021.487905979 | -0.000082 | depth boundary | [04-near_tie-freiburg3_long_office_household-1341848021.487905979.png](../figures/day27/failure-cases/04-near_tie-freiburg3_long_office_household-1341848021.487905979.png) |
| near_tie | freiburg3_sitting_static | 1341845706.563559055 | +0.000046 | depth boundary | [05-near_tie-freiburg3_sitting_static-1341845706.563559055.png](../figures/day27/failure-cases/05-near_tie-freiburg3_sitting_static-1341845706.563559055.png) |
| regression | freiburg3_long_office_household | 1341848027.711025953 | +0.010034 | textureless; TTA pseudo-consistency | [06-regression-freiburg3_long_office_household-1341848027.711025953.png](../figures/day27/failure-cases/06-regression-freiburg3_long_office_household-1341848027.711025953.png) |
| regression | freiburg3_long_office_household | 1341848003.142626047 | +0.011549 | textureless; TTA pseudo-consistency | [07-regression-freiburg3_long_office_household-1341848003.142626047.png](../figures/day27/failure-cases/07-regression-freiburg3_long_office_household-1341848003.142626047.png) |
| regression | freiburg3_long_office_household | 1341848052.914694071 | +0.017011 | textureless; TTA pseudo-consistency | [08-regression-freiburg3_long_office_household-1341848052.914694071.png](../figures/day27/failure-cases/08-regression-freiburg3_long_office_household-1341848052.914694071.png) |

The diagnostic labels describe visible co-occurrence only; they are not causal annotations. The three highest positive ΔAUSE rows are reported as regressions and are not removed.

## Limitations

- Quantitative evaluation is limited to indoor TUM RGB-D sequences.
- 3D reconstruction uses ground-truth camera intrinsics and poses.
- TTA requires four UniDepth inference passes per frame plus CPU feature and calibration work.
- The calibrator may degrade under domain shift.
- Dynamic World 2 (DW2) has no ground-truth depth in this project and is not quantitatively evaluated.
