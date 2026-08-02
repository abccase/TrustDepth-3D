<p align="center">
  <img src="./trustdepth3d-hero.svg" width="100%" alt="TrustDepth-3D converts frozen monocular depth confidence into calibrated bad-depth probability for selective 3D filtering">
</p>

<p align="center">
  <a href="#reproducibility"><img alt="Reproducible study" src="https://img.shields.io/badge/study-frozen%20%26%20reproducible-52D6B4"></a>
  <a href="artifacts/reports/final-audit.md"><img alt="422 tests passed" src="https://img.shields.io/badge/tests-422%20passed-52D6B4"></a>
  <a href="pyproject.toml"><img alt="Python 3.11" src="https://img.shields.io/badge/python-3.11-91A0B5"></a>
  <a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/code%20license-MIT-91A0B5"></a>
  <a href="https://github.com/lpiccinelli-eth/UniDepth"><img alt="Built on UniDepthV2" src="https://img.shields.io/badge/upstream-UniDepthV2-FF7868"></a>
</p>

<p align="center">
  <a href="artifacts/reports/final-results.md">Final results</a> ·
  <a href="docs/report/trustdepth3d_report.md">Technical report</a> ·
  <a href="artifacts/reports/trustdepth3d-demo.mp4">75-second demo</a> ·
  <a href="docs/protocol.md">Frozen protocol</a>
</p>

TrustDepth-3D is a completed reliability study for monocular metric depth. It converts UniDepthV2's image-relative confidence into a cross-frame probability that a pixel exceeds a fixed depth-error threshold, then uses that probability to reject risky 3D points. The UniDepthV2 backbone and predicted depth remain frozen.

> **Held-out result.** Across three sequence-disjoint TUM RGB-D test sequences (275 frames; 1,126,400 evaluated pixels), the proposed model reaches AUROC `0.731466`, ECE `0.080200`, and Brier score `0.108237`. TTA-only ranks errors slightly better; TrustDepth-3D's supported contribution is substantially better probability calibration and a useful 3D precision–recall trade-off.

## Why TrustDepth-3D

The [official UniDepthV2 documentation](https://github.com/lpiccinelli-eth/UniDepth/blob/main/assets/docs/V2_README.md) describes confidence as estimated scale-invariant log error with meaning relative to one input image. That is useful for ordering pixels within a frame, but it does not directly answer a cross-frame question:

> How likely is this pixel's predicted depth to be wrong by more than 25%?

A fixed raw-confidence threshold can therefore behave differently across scenes, ranges, and frames. TrustDepth-3D studies whether a small train-only calibrator can close that semantic gap without fine-tuning the foundation model or editing its depth output.

## Research Contributions

- **Frozen-backbone calibration** — converts existing UniDepthV2 signals into `p_bad` without retraining UniDepthV2 or changing predicted depth.
- **Leakage-safe evaluation** — separates complete TUM trajectories across train, validation, and one-shot held-out test splits.
- **Interpretable reliability model** — freezes a three-feature logistic calibrator using raw risk, within-frame percentile, and TTA disagreement.
- **Downstream 3D evidence** — measures how probability-guided point rejection changes fused-cloud precision, recall, and F-score.

## Method at a Glance

A pixel is labelled bad when its absolute log-depth error exceeds the preregistered `log(1.25)` threshold:

```math
y_{\mathrm{bad}}(u,v)=\mathbb{1}\!\left[\left|\log d_{\mathrm{pred}}(u,v)-\log d_{\mathrm{gt}}(u,v)\right|>\log(1.25)\right]
```

The frozen logistic model estimates:

```math
p_{\mathrm{bad}}(u,v)=P\!\left(y_{\mathrm{bad}}(u,v)=1\mid \mathbf{x}(u,v)\right)
```

Ground-truth depth defines labels during training and evaluation only. It is never part of the deployable feature vector.

| Frozen feature | Role |
|---|---|
| `raw_risk` | UniDepthV2 confidence after a train-only direction decision |
| `raw_percentile` | Within-frame rank that removes arbitrary image-level scale |
| `tta_log_std` | Log-depth disagreement across flip and resolution perturbations |

The repository retains six candidate features for reproducible ablations, but validation froze the first three above before the test split was opened. Risk scores only order optional rejection; they never modify predicted depth.

<p align="center">
  <img src="./artifacts/figures/day15-17/freiburg1_xyz-1305031102.175304-features.png" width="100%" alt="Six TrustDepth-3D pixel features on a TUM RGB-D frame">
</p>

## Held-out Results

### Ranking and probability calibration

Macro means across the three held-out test sequences are shown below. Higher is better for AUROC/AUPRC; lower is better for AUSE/ECE/Brier. Bold marks the best value in this fixed comparison, not a broader benchmark claim.

| Method | AUROC ↑ | AUPRC ↑ | AUSE ↓ | ECE ↓ | Brier ↓ |
|---|---:|---:|---:|---:|---:|
| raw-confidence | 0.626666 | 0.252211 | 0.057864 | 0.432240 | 0.366801 |
| raw-percentile | 0.626699 | 0.253751 | 0.057895 | 0.378650 | 0.309364 |
| tta-only | **0.752411** | **0.428081** | **0.047430** | 0.380799 | 0.289768 |
| isotonic-raw | 0.612469 | 0.241524 | 0.061265 | **0.080053** | 0.117660 |
| proposed-logistic | 0.731466 | 0.410946 | 0.047523 | 0.080200 | **0.108237** |

Source: [`artifacts/metrics/test-methods.csv`](artifacts/metrics/test-methods.csv), selector `split=test, aggregation=macro_mean`.

The 2,000-sample whole-sequence bootstrap gives proposed-minus-TTA AUSE `+0.000093`, with a 95% interval crossing zero, and ECE `−0.300600`, with its interval entirely below zero. The evidence supports better calibration, not better ranking.

<p align="center">
  <img src="./artifacts/figures/day21/test-methods/proposed-logistic/pooled.png" width="72%" alt="Held-out reliability diagram for the proposed logistic calibration model">
</p>

### Reliability-aware 3D filtering

At 80% target point coverage, the proposed method removes many outlying voxels and raises precision, while discarding observations necessarily lowers recall.

| Method | Coverage | Precision ↑ | Recall ↑ | F-score ↑ |
|---|---:|---:|---:|---:|
| all-points | 1.0 | 0.323431 | **0.610123** | 0.414615 |
| tta-only | 0.8 | 0.467658 | 0.435874 | **0.439336** |
| proposed-logistic | 0.8 | **0.486028** | 0.417299 | 0.434235 |

Source: [`artifacts/metrics/test-pointclouds.csv`](artifacts/metrics/test-pointclouds.csv), macro rows with a 2 cm voxel and 5 cm match threshold.

<p align="center">
  <img src="./artifacts/figures/day25/macro-precision-recall-coverage.png" width="100%" alt="Fused point-cloud precision, recall, and F-score across retained coverage">
</p>

At full coverage, base and proposed depth are exactly equal over 62,951,062 valid pixels: AbsRel `0.125357`, RMSE `0.699272 m`, and δ1 `0.867178`. On the reference RTX 3060 Laptop GPU, base level-5 inference averages `44.337 ms`; four-pass TTA averages `174.603 ms`, followed by `55.719 ms` feature construction and `9.337 ms` calibration on CPU. This implementation is an offline study, not a real-time system.

## Reproducibility

The experiment is frozen at the sequence level to prevent neighbouring frames from leaking across splits.

| Split | TUM RGB-D sequences |
|---|---|
| Debug | `freiburg1_xyz` |
| Train | `freiburg1_desk`, `freiburg1_room`, `freiburg2_xyz`, `freiburg2_desk` |
| Validation | `freiburg1_360`, `freiburg2_desk_with_person` |
| Test | `freiburg3_long_office_household`, `freiburg3_sitting_static`, `freiburg3_walking_xyz` |

Reproducibility safeguards include:

- train-only direction fitting, scaling, and calibration;
- frozen feature order, threshold, split, and test lock;
- SHA-256 identities for models, source, configuration, and outputs;
- content-addressed stage manifests—an existing file alone never authorizes a skip;
- `422 passed, 0 failed`, Ruff clean, publication consistency checks, and a verified 75-second H.264 demo.

The full release evidence is in the [`final audit`](artifacts/reports/final-audit.md), [`artifact manifest`](artifacts/reports/artifact-manifest.json), and [`frozen protocol`](docs/protocol.md).

## Quick Start

### Requirements

- Ubuntu or another CUDA-capable Linux host
- Python `3.11` (`>=3.11,<3.12`)
- NVIDIA GPU for UniDepth inference
- TUM RGB-D sequences placed or symlinked under `data/raw/tum/`

Clone the pinned UniDepth submodule and create the environment:

```bash
git clone --recursive https://github.com/abccase/TrustDepth-3D.git
cd TrustDepth-3D
python3.11 -m venv .venv
.venv/bin/pip install -e ".[dev]"
make doctor
make test
```

Sequence directory names must match [`configs/splits/tum_rgbd.yaml`](configs/splits/tum_rgbd.yaml). Dataset acquisition is a deliberate user step because TUM data is governed separately and is not redistributed here.

### Reproduction entry points

```bash
# Complete 52-frame smoke workflow, including base and TTA inference.
make reproduce-debug

# Rebuild models, figures, 3D metrics, report, and manifest from frozen caches.
make reproduce-results

# Optional: resample and infer every frozen split before rebuilding results.
make reproduce-from-data
```

| Entry point | Expected cost on the reference setup |
|---|---|
| `make reproduce-debug` | ~70 s cold; ~2 s when all 7/7 stage manifests are reused |
| `make reproduce-results` | CPU-heavy; allow 5–10 min and less than 1 GiB additional space |
| `make reproduce-from-data` | Can take hours; allow at least 30 GiB free beyond the ~12 GiB dataset |

See [`docs/protocol.md`](docs/protocol.md) for the frozen analysis contract and [`scripts/run_all.sh`](scripts/run_all.sh) for stage orchestration.

## Repository Map

| Path | Responsibility |
|---|---|
| [`src/trustdepth3d/`](src/trustdepth3d/) | Data adapters, TTA features, calibration, metrics, 3D fusion, and CLI pipelines |
| [`configs/`](configs/) | Frozen experiment settings and sequence-disjoint split definitions |
| [`tests/`](tests/) | Unit, pipeline, publication, and reproducibility guards |
| [`artifacts/metrics/`](artifacts/metrics/) | Machine-readable frozen held-out results |
| [`artifacts/figures/`](artifacts/figures/) | Publication and failure-analysis figures |
| [`artifacts/reports/`](artifacts/reports/) | Final results, audit, manifest, demo, and supporting reports |
| [`docs/`](docs/) | Technical report and preregistered protocol |
| [`scripts/`](scripts/) | Dataset helper, staged reproduction, and demo generation |

## Scope, Limitations, and Research Integrity

- Quantitative evidence is limited to indoor TUM RGB-D sequences; the reported values are not universal calibration guarantees.
- 3D fusion uses ground-truth intrinsics and poses to isolate depth filtering, so this is not a complete autonomous SLAM evaluation.
- Four-pass TTA substantially increases latency and is intended for offline analysis in this implementation.
- Calibration can degrade under sensor, model, threshold, or domain shift and should be refitted under a new deployment distribution.
- Dynamic World 2 is not quantitatively evaluated because no ground-truth depth is available for it in this project.

Negative and mixed results are retained. In particular, TTA-only remains the stronger held-out ranker, and isotonic calibration has a marginally lower ECE than the proposed model. TrustDepth-3D claims improved probability calibration over raw/TTA scores and measured downstream filtering behaviour—not a new depth estimator, universal uncertainty model, or ranking improvement.

## Citation

If this repository supports your work, cite it as software:

```bibtex
@software{trustdepth3d2026,
  author  = {abccase},
  title   = {TrustDepth-3D: Calibrated Bad-Depth Probabilities for Reliability-Aware 3D Filtering},
  year    = {2026},
  url     = {https://github.com/abccase/TrustDepth-3D}
}
```

## Attribution and License

Original TrustDepth-3D code is released under the [MIT License](LICENSE). The pinned [UniDepth](https://github.com/lpiccinelli-eth/UniDepth) submodule, upstream code, and pretrained weights are separately governed by CC BY-NC 4.0; the MIT License does not cover them and their non-commercial conditions still apply. TUM RGB-D data remains governed by the benchmark provider's terms and is not redistributed by this repository. See [`NOTICE`](NOTICE) before using or redistributing third-party material.
