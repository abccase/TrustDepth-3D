# TrustDepth-3D

**Calibrated bad-depth probabilities and reliability-aware 3D filtering for frozen UniDepthV2.**

TrustDepth-3D converts UniDepthV2's image-relative confidence into cross-frame bad-depth probabilities and uses them to reject unreliable 3D points without retraining the foundation model.

UniDepthV2 already predicts metric depth and a useful confidence ordering, but its official confidence contract is relative within one input rather than an absolute probability. TrustDepth-3D keeps the upstream model and depth values frozen, fits a small train-only calibrator, and evaluates whether its probabilities improve 2D reliability and downstream point-cloud filtering. On three held-out TUM RGB-D sequences, the proposed method reaches macro AUROC `0.731466`, ECE `0.080200`, and 80%-coverage 3D precision/F-score `0.486028/0.434235`. The result is deliberately mixed: TTA-only ranks errors slightly better, while the proposed method calibrates probabilities substantially better.

[Final results](artifacts/reports/final-results.md) · [Technical report](docs/report/trustdepth3d_report.md) · [75-second demo](artifacts/reports/trustdepth3d-demo.mp4) · [Reproduction protocol](docs/protocol.md)

## Motivation

The [official UniDepthV2 documentation](https://github.com/lpiccinelli-eth/UniDepth/blob/main/assets/docs/V2_README.md) defines confidence as estimated scale-invariant log error and says it is a ranking relative within one input, without absolute probabilistic meaning. That is useful for ordering pixels inside one image, but it does not directly answer a cross-frame decision such as “is this pixel's depth likely to be wrong by more than 25%?”

TrustDepth-3D studies that gap. A pixel is labeled bad when its absolute log-depth error exceeds `log(1.25)`. A frozen logistic calibrator estimates `p_bad` from training sequences only. Test data is never used to select features, fit a model, or choose a threshold.

## Method

```mermaid
flowchart LR
    RGB[RGB frame] --> U[Frozen UniDepthV2]
    U --> D[Metric depth]
    U --> C[Raw confidence]
    RGB --> T[Flip + resolution TTA]
    D --> F[Six pixel features]
    C --> F
    T --> F
    F --> P[Train-only logistic calibrator]
    P --> R[p_bad]
    D --> K[Optional risk-based point rejection]
    R --> K
    K --> V[Deterministic voxel fusion]
```

The deployable feature vector contains no ground-truth value:

| Feature | Purpose |
|---|---|
| `raw_risk` | UniDepthV2 confidence after a train-only direction decision |
| `raw_percentile` | within-frame rank that removes arbitrary image-level scale |
| `tta_log_std` | log-depth disagreement across flip and resolution perturbations |
| `rgb_grad` | image-boundary context |
| `depth_log_grad` | predicted depth-discontinuity context |
| `log_depth` | range context |

Validation froze the first three features for the proposed logistic model. Five methods are compared: raw confidence, raw percentile, TTA-only, isotonic raw calibration, and proposed logistic calibration. Risk scores only order optional rejection; they never modify predicted depth.

## Dataset protocol

Experiments use the official [TUM RGB-D SLAM benchmark](https://cvg.cit.tum.de/data/datasets/rgbd-dataset). Sequences, rather than neighboring frames, are split to prevent trajectory leakage:

| Split | Sequences |
|---|---|
| Debug | `freiburg1_xyz` |
| Train | `freiburg1_desk`, `freiburg1_room`, `freiburg2_xyz`, `freiburg2_desk` |
| Validation | `freiburg1_360`, `freiburg2_desk_with_person` |
| Test | `freiburg3_long_office_household`, `freiburg3_sitting_static`, `freiburg3_walking_xyz` |

The held-out test comparison contains 275 sampled frames and 1,126,400 evaluated pixels. The one-shot test lock, model hashes, source hashes, and exact split protocol are retained under `artifacts/`.

## Results

Macro means across the three test sequences are shown below. Higher is better for AUROC/AUPRC; lower is better for AURC/AUSE/ECE/Brier. Bold marks the best value in this fixed table, not a broader benchmark claim.

| Method | AUROC ↑ | AUPRC ↑ | AURC ↓ | AUSE ↓ | ECE ↓ | Brier ↓ |
|---|---:|---:|---:|---:|---:|---:|
| raw-confidence | 0.626666 | 0.252211 | 0.102279 | 0.057864 | 0.432240 | 0.366801 |
| raw-percentile | 0.626699 | 0.253751 | 0.102310 | 0.057895 | 0.378650 | 0.309364 |
| tta-only | **0.752411** | **0.428081** | **0.091845** | **0.047430** | 0.380799 | 0.289768 |
| isotonic-raw | 0.612469 | 0.241524 | 0.105681 | 0.061265 | **0.080053** | 0.117660 |
| proposed-logistic | 0.731466 | 0.410946 | 0.091938 | 0.047523 | 0.080200 | **0.108237** |

Source: [`artifacts/metrics/test-methods.csv`](artifacts/metrics/test-methods.csv), rows `split=test, aggregation=macro_mean`. Isotonic has a slightly lower ECE than proposed (`0.080053` versus `0.080200`), while proposed has the best Brier score. The preregistered whole-sequence bootstrap finds proposed-minus-TTA AUSE `+0.000093`, with a 95% interval crossing zero, and ECE `-0.300600`, with its interval entirely below zero. We therefore claim better calibration, not better ranking.

At 80% target point coverage, the proposed method trades recall for higher precision:

| Method | Coverage | Precision ↑ | Recall ↑ | F-score ↑ |
|---|---:|---:|---:|---:|
| all-points | 1.0 | 0.323431 | 0.610123 | 0.414615 |
| tta-only | 0.8 | 0.467658 | **0.435874** | **0.439336** |
| proposed-logistic | 0.8 | **0.486028** | 0.417299 | 0.434235 |

Source: [`artifacts/metrics/test-pointclouds.csv`](artifacts/metrics/test-pointclouds.csv), macro rows using a 2 cm voxel and 5 cm match threshold. At full coverage, base and proposed depth are exactly equal over 62,951,062 valid pixels: AbsRel `0.125357`, RMSE `0.699272 m`, and δ1 `0.867178`.

On an RTX 3060 Laptop GPU, base level-5 inference averages `44.337 ms`; four-pass TTA averages `174.603 ms`, followed by `55.719 ms` feature construction and `9.337 ms` calibration on CPU. This implementation is an offline reliability study, not a real-time system.

## Reproduction

Requirements are Python 3.11, the pinned UniDepth submodule, and a CUDA-capable host for inference. Clone recursively or initialize the existing checkout:

```bash
git submodule update --init --recursive
python3.11 -m venv .venv
.venv/bin/pip install -e ".[dev]"
make doctor
make test
```

Place or symlink the TUM sequences under `data/raw/tum/`. The split names must match `configs/splits/tum_rgbd.yaml`.

```bash
# Complete 52-frame smoke workflow, including UniDepth base/TTA inference.
make reproduce-debug

# Rebuild models, validation figures, 3D metrics, report, and manifest from
# existing frozen feature tables and point clouds; no UniDepth inference.
make reproduce-results

# Optional: resample and infer every frozen split before rebuilding results.
make reproduce-from-data

# Regenerate canonical publication tables and the English report.
MPLCONFIGDIR=artifacts/cache/matplotlib .venv/bin/td3d publish-results

# Rebuild the deterministic 75-second H.264 demo.
bash scripts/make_demo_video.sh
```

On the reference 6 GiB RTX 3060 Laptop GPU, `reproduce-debug` took 70 seconds cold and 2 seconds with all 7/7 stage manifests reused. Allow roughly 1 GiB of additional cache. `reproduce-results` is CPU-heavy because it recomputes point-cloud nearest-neighbor metrics; allow 5–10 minutes and less than 1 GiB. `reproduce-from-data` can take hours and should have at least 30 GiB free in addition to the roughly 12 GiB dataset.

Stage reuse requires exact input/output SHA-256 matches. Existing files alone never authorize a skip, and any failed stage stops before downstream reports are written. The debug train/validation aliases are smoke-test views of one sequence and have no scientific status.

## Scope and limitations

- Quantitative evidence is limited to indoor TUM RGB-D sequences.
- 3D fusion uses ground-truth intrinsics and poses to isolate depth filtering.
- Four-pass TTA substantially increases latency.
- Calibration may degrade under sensor or domain shift.
- Dynamic World 2 is not quantitatively evaluated because this project has no ground-truth depth for it.

## Attribution and license

Original TrustDepth-3D code is released under the [MIT License](LICENSE). The bundled [UniDepth](https://github.com/lpiccinelli-eth/UniDepth) submodule, code, and pretrained weights are separately licensed upstream under CC BY-NC 4.0; the MIT License does not cover them and their non-commercial conditions still apply. TUM RGB-D data remains governed by the benchmark provider's terms. See [NOTICE](NOTICE) before using or redistributing third-party material.
