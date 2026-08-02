# TrustDepth-3D: Calibrating Image-Relative Monocular Depth Confidence for Reliable 3D Filtering

## Abstract

Monocular metric-depth foundation models make dense geometry accessible from a single RGB image, but downstream 3D systems also need to know which predictions should be trusted. UniDepthV2 exposes a confidence output described by its authors as estimated scale-invariant log error and explicitly scoped to relative ranking within one input. TrustDepth-3D asks whether that image-relative signal can be converted, without retraining the backbone, into a probability that a pixel exceeds a fixed bad-depth threshold across frames. The method freezes UniDepthV2, combines raw confidence, within-frame percentile, test-time-augmentation disagreement, RGB gradient, predicted-depth gradient, and log depth, and fits a train-only logistic calibrator. Evaluation uses sequence-disjoint train, validation, and test partitions of the TUM RGB-D benchmark. On three held-out test sequences, the proposed method obtains a macro AUROC of `0.731466`, ECE of `0.080200`, and Brier score of `0.108237`. At 80% target point coverage it obtains a macro 3D precision of `0.486028` and F-score of `0.434235`. TTA-only has slightly stronger ranking, with AUSE `0.047430` versus `0.047523`; the sequence-bootstrap AUSE interval crosses zero, so this study does not claim a ranking improvement. The calibrated model instead provides a large probability-calibration gain over TTA-only. The main limitations are the small indoor benchmark, ground-truth poses and intrinsics in 3D fusion, four-pass TTA cost, and possible domain shift.

## Introduction

Metric depth prediction is valuable because it converts image measurements into an approximate geometric scene representation. Yet a depth map alone does not tell an application whether a particular surface estimate is safe to fuse. A mapping pipeline that accepts every prediction can accumulate floating surfaces, expand object boundaries, and introduce inconsistent geometry. A confidence output can help only when its semantics match the decision being made. Relative confidence within a single image is sufficient for ranking pixels in that image, but it is not necessarily comparable between rooms, cameras, lighting conditions, or frames.

The official [UniDepthV2 confidence documentation](https://github.com/lpiccinelli-eth/UniDepth/blob/main/assets/docs/V2_README.md) states that confidence estimates scale-invariant log error, is a ranking relative within one input, and has no absolute meaning such as heteroscedastic noise modelling. That boundary motivates the central question here: can a lightweight calibrator turn the frozen model's signal into a cross-frame probability of bad depth? The target event is fixed before test evaluation as absolute log-depth error greater than `log(1.25)`. A probability has a concrete interpretation under that label, whereas raw confidence does not.

TrustDepth-3D is deliberately narrow. It does not fine-tune UniDepthV2, change its depth prediction, or claim a new monocular depth estimator. It treats the upstream model as a frozen feature provider and measures ranking, calibration, selective prediction, and filtered point-cloud behavior. This separation keeps any change in downstream reliability attributable to the calibration layer rather than backbone adaptation.

The contribution is an end-to-end reproducible study of that conversion. It defines a leakage-safe sequence split, a six-dimensional pixel representation, train-only direction and calibrator fitting, five frozen risk methods, one-shot held-out test evaluation, 3D filtering, runtime measurement, feature/label/coverage sensitivity, and ranked failure inspection. Positive and negative outcomes are retained. In particular, the proposed probabilities calibrate much better than TTA-only, but the proposed ranking does not reliably beat TTA-only on this test set.

## Related Context

[UniDepth](https://github.com/lpiccinelli-eth/UniDepth) predicts metric depth and camera geometry from an RGB image. UniDepthV2 adds a confidence output and supports a resolution-level trade-off. TrustDepth-3D consumes the V2 depth and confidence outputs through a pinned upstream submodule. Upstream weights, code commit, input configuration, and cache identities are recorded so that experiments do not silently drift.

This study uses the official [TUM RGB-D benchmark](https://cvg.cit.tum.de/data/datasets/rgbd-dataset), which provides synchronized RGB and depth observations plus motion-capture trajectories. The benchmark's registered depth convention makes pixelwise comparison possible, while camera trajectories enable world-coordinate fusion. The task here differs from the benchmark's usual camera-trajectory evaluation: ground-truth depth labels confidence quality, and ground-truth poses are used only to isolate the effect of point rejection in reconstruction.

Uncertainty ranking and probability calibration answer different questions. AUROC and AUPRC assess discrimination of the fixed bad-depth label. Risk-coverage curves, AURC, and AUSE assess how rapidly retained prediction error falls as high-risk pixels are removed. ECE and Brier score assess whether reported probabilities align with empirical bad-depth frequency. A monotonic transform can preserve ranking while changing probability calibration; conversely, a feature can improve ranking without producing meaningful probabilities. The experiment therefore reports both families rather than presenting one as a proxy for the other.

Selective 3D fusion adds a second downstream view. Removing points can raise precision by rejecting geometry far from the ground-truth cloud, but it can also lower recall because fewer surfaces remain. F-score exposes that trade-off. All 3D comparisons use the same voxel size and distance threshold, and coverage is selected stably per frame so tied scores do not make results nondeterministic.

## Method

For each RGB frame, frozen UniDepthV2 produces metric depth and raw confidence at resolution level 5. Three additional forward passes create a fixed TTA set: horizontal flip, lower resolution level 3, and higher resolution level 7. Predictions are aligned to the base frame. The calibration layer then computes six pixel features: signed raw risk after a train-only direction decision; within-image raw-risk percentile; standard deviation of log depth across TTA predictions; RGB gradient magnitude; log-depth gradient magnitude; and log predicted depth.

The first two features separate the upstream ordering from its image-specific scale. The percentile is intentionally relative and bounded. TTA log standard deviation measures prediction instability under transformations that should preserve scene structure. RGB and depth gradients provide boundary context, where mixed pixels and sharp discontinuities often produce error. Log depth allows a shallow model to account for range-dependent behavior. No ground-truth value or test statistic is available to these deployment features.

The binary label is one when valid predicted and ground-truth depth differ by more than a multiplicative factor of 1.25, equivalently when absolute log-depth error exceeds `log(1.25)`. A logistic regression is fitted only on train feature rows. Validation selects the first three features as the frozen proposed model: raw risk, raw percentile, and TTA log standard deviation. Isotonic calibration on raw risk, empirical train CDF mappings for raw and TTA scores, and the uncalibrated raw signals form comparison methods. All scorers and their training-table hashes are frozen before opening test metrics.

At inference time the proposed logistic scorer outputs `p_bad`. Sorting this probability yields a selective mask for a target coverage. Crucially, the system never edits depth values: at full coverage the proposed and base depth maps are byte-for-byte equal in the evaluated stream. For 3D evaluation, retained pixels are pinhole-unprojected, transformed with the ground-truth world pose, and fused with deterministic voxel averaging. Point-cloud precision is the fraction of predicted voxels within 5 cm of the reference, recall reverses that query, and F-score is their harmonic mean.

The data flow is `RGB → frozen UniDepthV2 → depth/raw confidence/TTA → six features → train-only calibrator → p_bad → optional point rejection → voxel fusion`. Every expensive stage has a content-addressed completion manifest. A stage is reusable only when all input and output hashes match. This prevents partial or stale outputs from being presented as a complete reproduction.

## Experiments

The frozen protocol uses four training sequences (`freiburg1_desk`, `freiburg1_room`, `freiburg2_xyz`, `freiburg2_desk`), two validation sequences (`freiburg1_360`, `freiburg2_desk_with_person`), and three test sequences (`freiburg3_long_office_household`, `freiburg3_sitting_static`, `freiburg3_walking_xyz`). Splitting by sequence rather than frame prevents adjacent observations of the same trajectory from leaking across partitions. The held-out comparison contains 275 sampled frames and 1,126,400 evaluated pixels. Test evaluation is recorded as a single frozen run; the test split is not used for model fitting or feature selection.

Source: `artifacts/metrics/test-methods.csv`, rows `split=test, aggregation=macro_mean`.

| Method | AUROC ↑ | AUPRC ↑ | AUSE ↓ | ECE ↓ | Brier ↓ |
|---|---:|---:|---:|---:|---:|
| raw-confidence | 0.626666 | 0.252211 | 0.057864 | 0.432240 | 0.366801 |
| raw-percentile | 0.626699 | 0.253751 | 0.057895 | 0.378650 | 0.309364 |
| tta-only | 0.752411 | 0.428081 | 0.047430 | 0.380799 | 0.289768 |
| isotonic-raw | 0.612469 | 0.241524 | 0.061265 | 0.080053 | 0.117660 |
| proposed-logistic | 0.731466 | 0.410946 | 0.047523 | 0.080200 | 0.108237 |

The proposed logistic method improves probability calibration over raw confidence and TTA-only. It records ECE `0.080200` compared with `0.380799` for TTA-only. The proposed Brier score is `0.108237` compared with `0.289768`. Ranking is mixed: TTA-only has macro AUROC `0.752411` and AUSE `0.047430`, while proposed has `0.731466` and `0.047523`. The 2,000-sample whole-sequence bootstrap gives proposed-minus-TTA AUSE `+0.000093` with 95% interval `[-0.005655, +0.004679]`, which crosses zero. The ECE difference is `-0.300600` with interval `[-0.400953, -0.236873]`, entirely below zero. This supports a calibration improvement, not a ranking-improvement claim.

![Proposed reliability and risk-coverage curves](../../artifacts/figures/day21/test-methods/proposed-logistic/pooled.png)

Source: `artifacts/metrics/test-pointclouds.csv`, macro rows at 80% target coverage, with all-points at 100%.

| Method | Coverage | Precision ↑ | Recall ↑ | F-score ↑ |
|---|---:|---:|---:|---:|
| all-points | 1.0 | 0.323431 | 0.610123 | 0.414615 |
| proposed-logistic | 0.8 | 0.486028 | 0.417299 | 0.434235 |

At 80% target coverage, proposed filtering raises macro precision from `0.323431` to `0.486028` and lowers recall from `0.610123` to `0.417299`. Its F-score is `0.434235` versus `0.414615` for all points. This is a mixed but useful engineering result: risk-based filtering removes many outlying voxels, but no filtering method can avoid the geometric recall cost of discarding observations.

![3D precision/recall versus coverage](../../artifacts/figures/day25/macro-precision-recall-coverage.png)

The frozen depth stream confirms that scoring does not alter depth. At 100% coverage, base and proposed values are exactly equal over 62,951,062 valid pixels and 275 frames. Global depth metrics are AbsRel `0.125357`, RMSE `0.699272 m`, and δ1 `0.867178`.

Feature ablation shows that the first two within-frame confidence features alone are insufficient for the final ranking gain; adding TTA log standard deviation produces the largest broad change. Later spatial and depth-context features give smaller, non-monotonic changes, which is why validation froze the three-feature model rather than selecting the test-best variant.

![Feature ablation](../../artifacts/figures/day26/feature-ablation.png)

Runtime is measured on the same 50 frames after five unrecorded warm-ups per fresh process, with cache hits forbidden. Base level 5 averages `44.337 ms`, while the four-pass TTA inference averages `174.603 ms`. Feature construction and calibration add `55.719 ms` and `9.337 ms`, respectively, for a measured serial total of `239.659 ms` per frame. Peak recorded TTA VRAM is `501.939 MiB` on the reference RTX 3060 Laptop GPU. The method is therefore suitable for offline filtering in this implementation, not a real-time claim.

Failure cases are selected numerically by per-frame proposed-minus-raw AUSE: three strongest improvements, two nearest ties, and three strongest regressions. The regressions remain in the report. Visual labels such as depth boundary, textureless region, motion blur, or TTA pseudo-consistency describe co-occurrence only and are not causal annotations.

![Strongest retained regression](../../artifacts/figures/day27/failure-cases/08-regression-freiburg3_long_office_household-1341848052.914694071.png)

## Limitations and Conclusion

The evaluation covers only nine quantitative train/validation/test sequences from one indoor RGB-D benchmark. Three held-out test sequences are enough to expose sequence variation, but not enough to establish broad generalization. The calibrated probabilities may shift under new sensors, outdoor scenes, weather, reflective materials, or a different upstream checkpoint. Additional datasets would require a new preregistered protocol rather than interpreting these TUM numbers as universal.

The 3D experiment uses ground-truth intrinsics and camera poses. This isolates depth-confidence filtering from tracking drift, but it does not represent a complete autonomous SLAM stack. Point-cloud precision and recall also depend on the fixed 2 cm voxel size and 5 cm correspondence threshold. Coverage results are reported absolutely under those settings; they should not be extrapolated to arbitrary reconstruction resolutions.

TTA is computationally expensive because it requires four UniDepth passes plus CPU feature construction. The measured serial pipeline is several times slower than base inference. The cache and stage-manifest design makes offline studies reproducible, but does not remove deployment cost. Future work could test whether a learned single-pass proxy reproduces TTA disagreement, but that would be a different training claim and is outside this frozen-backbone study.

The method also inherits upstream failure modes. A set of perturbations can agree while being jointly wrong, so low TTA variation is not proof of accurate depth. The logistic model is shallow and intentionally interpretable, but its probabilities are only calibrated for the training distribution and label definition. Recalibration would be required when the sensor, model, or bad-depth threshold changes.

Within those limits, TrustDepth-3D demonstrates a useful distinction. UniDepthV2 raw confidence already carries error-ranking information, but its official semantics do not provide a cross-frame probability. A small train-only layer can substantially improve probability calibration and can reject point-cloud outliers without changing the foundation model or depth values. The held-out result is deliberately mixed: TTA-only remains the stronger ranker by the reported macro metrics, while proposed logistic probabilities are much better calibrated and offer a favorable precision/recall trade in filtered 3D fusion. That measured boundary is the main result.
