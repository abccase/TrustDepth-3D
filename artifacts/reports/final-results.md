# TrustDepth-3D final results

This file is generated from frozen machine-readable artifacts. Values use test macro means across three held-out TUM RGB-D sequences unless stated otherwise.

## 2D bad-depth ranking and calibration

Source: `artifacts/metrics/test-methods.csv`, selector `split=test, aggregation=macro_mean`.

| Method | AUROC ↑ | AUPRC ↑ | AURC ↓ | AUSE ↓ | ECE ↓ | Brier ↓ |
|---|---:|---:|---:|---:|---:|---:|
| raw-confidence | 0.626666 | 0.252211 | 0.102279 | 0.057864 | 0.432240 | 0.366801 |
| raw-percentile | 0.626699 | 0.253751 | 0.102310 | 0.057895 | 0.378650 | 0.309364 |
| tta-only | 0.752411 | 0.428081 | 0.091845 | 0.047430 | 0.380799 | 0.289768 |
| isotonic-raw | 0.612469 | 0.241524 | 0.105681 | 0.061265 | 0.080053 | 0.117660 |
| proposed-logistic | 0.731466 | 0.410946 | 0.091938 | 0.047523 | 0.080200 | 0.108237 |

TTA-only ranks errors slightly better than the proposed logistic model, while the proposed model has substantially lower ECE and Brier. The preregistered sequence bootstrap reports that the AUSE difference CI crosses zero and the ECE difference CI is entirely below zero.

## 3D filtering at 80% target coverage

Source: `artifacts/metrics/test-pointclouds.csv`, selector `split=test, aggregation=macro_mean, target_coverage=0.8`; the all-points reference uses coverage 1.0.

| Method | Coverage | Precision ↑ | Recall ↑ | F-score ↑ |
|---|---:|---:|---:|---:|
| all-points | 1.0 | 0.323431 | 0.610123 | 0.414615 |
| raw-confidence | 0.8 | 0.421021 | 0.430264 | 0.408058 |
| raw-percentile | 0.8 | 0.421021 | 0.430265 | 0.408058 |
| tta-only | 0.8 | 0.467658 | 0.435874 | 0.439336 |
| isotonic-raw | 0.8 | 0.418869 | 0.432600 | 0.408322 |
| proposed-logistic | 0.8 | 0.486028 | 0.417299 | 0.434235 |

## Frozen depth and runtime

Source: `artifacts/metrics/test-depth-invariance.json`.

Depth is unchanged at 100% coverage over 275 frames: AbsRel `0.125357`, RMSE `0.699272 m`, and δ1 `0.867178`.

Source: `artifacts/metrics/runtime.csv`, using 50 uncached measured frames after five warm-ups.

| Variant | Mean ms | P50 ms | P95 ms | Peak VRAM MiB | Serial FPS |
|---|---:|---:|---:|---:|---:|
| base-l3 | 31.858 | 31.748 | 32.623 | 356.781 | 31.389 |
| base-l5 | 44.337 | 42.440 | 54.925 | 438.585 | 22.554 |
| base-l7 | 48.667 | 48.758 | 49.226 | 503.211 | 20.548 |
| tta-v1 | 174.603 | 167.381 | 213.918 | 501.939 | 5.727 |
| tta-v1-feature-cpu | 55.719 | 55.340 | 60.029 | 0.000 | 17.947 |
| tta-v1-calibrator-cpu | 9.337 | 9.002 | 12.316 | 0.000 | 107.102 |

## Feature ablation

Source: `artifacts/metrics/test-sensitivity.csv`, selector `experiment=feature_ablation, split=test, aggregation=macro_mean`.

| Features | AUROC ↑ | AUSE ↓ | ECE ↓ |
|---:|---:|---:|---:|
| 1 | 0.626666 | 0.057864 | 0.090667 |
| 2 | 0.626769 | 0.057814 | 0.085234 |
| 3 | 0.731466 | 0.047523 | 0.080200 |
| 4 | 0.731558 | 0.047368 | 0.080456 |
| 5 | 0.739550 | 0.046591 | 0.083922 |
| 6 | 0.733460 | 0.045481 | 0.074777 |
