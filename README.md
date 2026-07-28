# TrustDepth-3D

[![Status](https://img.shields.io/badge/status-under%20active%20development-orange)](#project-status)
[![Upstream](https://img.shields.io/badge/upstream-UniDepthV2-blue)](https://github.com/lpiccinelli-eth/UniDepth)
[![License](https://img.shields.io/badge/license-CC--BY--NC--4.0-lightgrey)](LICENSE)

**TrustDepth-3D** is a research-oriented fork of [UniDepth](https://github.com/lpiccinelli-eth/UniDepth) for reliable monocular 3D perception.

The project studies a practical question: *when should a robot trust a foundation model's metric-depth prediction?* Its goal is to convert image-relative depth confidence into a calibrated, cross-frame probability that a depth estimate is unreliable, then use that probability to suppress risky 3D points.

> **Project status — under active development.**  
> This repository currently contains the upstream UniDepth codebase. TrustDepth-3D modules, experiment scripts, trained calibrators, quantitative tables, and videos are planned work and are **not yet implemented or reported**.

## Motivation

UniDepthV2 provides monocular metric depth, predicted camera intrinsics, 3D points, and a pixel-level confidence output. However, its confidence is intended primarily as a relative ranking within an individual input image; it is not, by itself, a cross-image error probability.

A raw confidence threshold can therefore behave inconsistently across scenes, lighting conditions, and depth ranges. TrustDepth-3D will evaluate that limitation explicitly and add a lightweight calibration layer—without retraining the UniDepth backbone.

## Planned method

For each pixel \((u,v)\), TrustDepth-3D will estimate:

```math
p_{\mathrm{bad}}(u, v)
=
P\!\left(
\left|
\log d_{\mathrm{pred}}(u, v)
-
\log d_{\mathrm{gt}}(u, v)
\right|
>
\log(1.25)
\right).
```

During deployment, ground-truth depth is **not** used. It is used only to fit and evaluate the calibration model on development data.

The planned pipeline is:

1. Run frozen **UniDepthV2 ViT-S** to obtain metric depth, intrinsics, 3D points, and raw confidence.
2. Run lightweight test-time augmentations (horizontal flip and resolution variants).
3. Measure prediction disagreement and combine it with image and depth cues.
4. Fit a lightweight, sequence-disjoint calibrator (Logistic Regression as the primary model; Isotonic Regression as a baseline).
5. Produce a per-pixel risk map and reliable-point mask.
6. Filter or weight back-projected points before multi-frame 3D fusion.

The initial feature set is deliberately small and interpretable:

- UniDepth raw confidence;
- flip-consistency disagreement;
- multi-resolution disagreement;
- image-edge strength;
- predicted depth range;
- local depth gradient.

UniDepth remains frozen throughout the main study. The project does not claim to improve the underlying depth prediction itself; it evaluates whether unreliable predictions can be identified and excluded more honestly.

## Evaluation plan

The primary quantitative protocol will use public RGB-D sequences (initially TUM RGB-D) with **sequence-level** train/validation/test splits to prevent adjacent-frame leakage.

| Category | Planned metrics |
| --- | --- |
| Depth quality | AbsRel, RMSE, \(\delta_1\) |
| Bad-depth identification | AUROC, AUPRC |
| Uncertainty ranking | AUSE and sparsification curves |
| Probability calibration | ECE and Brier score |
| 3D reconstruction | outlier rate, precision, recall, F-score |
| Engineering cost | inference FPS, P95 latency, peak GPU memory |

The following comparisons are pre-planned:

| Method | Description |
| --- | --- |
| `all-points` | Keep all predicted 3D points. |
| `raw-confidence` | Threshold UniDepth's raw confidence directly. |
| `tta-only` | Use only test-time prediction disagreement. |
| `normalized-raw` | Normalize raw confidence independently per image. |
| `proposed` | Combine raw confidence, consistency cues, and calibrated risk. |

No numerical result is claimed until the complete protocol has run on held-out sequences.

## Project status

| Milestone | Status |
| --- | --- |
| Fork UniDepth and define the research protocol | Complete |
| Verify the UniDepthV2 ViT-S baseline | Planned |
| Build TUM RGB-D data and metric pipeline | Planned |
| Characterize raw-confidence reliability | Planned |
| Implement TTA features and calibration baselines | Planned |
| Fuse confidence-filtered 3D points | Planned |
| Run ablations and publish reproducible artifacts | Planned |

Progress is executed in gated stages. Each stage must produce logs, verification evidence, and a short status report before moving on to the next stage.

## Quick start: upstream baseline

Until TrustDepth-3D-specific code is added, use the upstream UniDepth workflow to verify the baseline environment.

```bash
git clone https://github.com/abccase/TrustDepth-3D.git
cd TrustDepth-3D

python -m venv .venv
source .venv/bin/activate

pip install -e . --extra-index-url https://download.pytorch.org/whl/cu118
python scripts/demo.py
```

The upstream project documents Linux, Python 3.10+, and CUDA 11.8+ as tested guidance. See the [UniDepth installation instructions](https://github.com/lpiccinelli-eth/UniDepth#installation) for CUDA, xFormers, and optional evaluation-extension details.

> The initial development target is a laptop GPU. If the ViT-S baseline exceeds available memory, reduce inference resolution and keep batch size at one; do not silently substitute a larger backbone.

## Planned repository additions

The following paths describe the intended TrustDepth-3D layer. They are not present yet.

```text
trustdepth/
  data/              # RGB-D sequence adapters and sequence-level splits
  inference/         # frozen UniDepthV2 export and TTA inference
  features/          # confidence, disagreement, edge, and depth features
  calibration/       # logistic and isotonic calibration baselines
  fusion/            # risk-aware point filtering and multi-frame fusion
  evaluation/        # depth, calibration, ranking, and 3D metrics
configs/              # fixed experiment configurations
scripts/              # reproducible dataset, inference, and evaluation entry points
results/              # generated artifacts; large assets remain untracked
```

## Fork relationship

| Component | Responsibility |
| --- | --- |
| [UniDepth](https://github.com/lpiccinelli-eth/UniDepth) | Upstream model, pretrained weights, depth/intrinsics/point inference, and original training/evaluation infrastructure. |
| TrustDepth-3D | Planned reliability calibration, risk-aware 3D filtering, sequence-disjoint evaluation, and reproducible experimental analysis. |

This repository is a research fork, not an official UniDepth release. Please direct upstream-model bugs and feature requests to the [UniDepth repository](https://github.com/lpiccinelli-eth/UniDepth/issues).

## Reproducibility principles

- Freeze the UniDepth backbone for the main experiments.
- Fit calibration models only on training sequences.
- Select methods and thresholds only on validation sequences.
- Keep held-out test sequences untouched until the final evaluation.
- Record model revision, configuration, data split, latency, and GPU memory for every reported result.
- Report negative results and failed ablations rather than silently removing them.

## License

This repository inherits the upstream [CC BY-NC 4.0 license](LICENSE). Please review its non-commercial terms before using or redistributing the code.

## Acknowledgements

TrustDepth-3D is built on the excellent [UniDepth](https://github.com/lpiccinelli-eth/UniDepth) project by Luigi Piccinelli and collaborators. We thank the original authors for releasing their code and pretrained models.

## Citation

TrustDepth-3D does not yet have a paper or citable technical report. If this repository helps your work, please cite the upstream UniDepth publications:

```bibtex
@inproceedings{piccinelli2024unidepth,
  title     = {UniDepth: Universal Monocular Metric Depth Estimation},
  author    = {Piccinelli, Luigi and Yang, Yung-Hsu and Sakaridis, Christos and Segu, Mattia and Li, Siyuan and Van Gool, Luc and Yu, Fisher},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2024}
}

@misc{piccinelli2025unidepthv2,
  title         = {UniDepthV2: Universal Monocular Metric Depth Estimation Made Simpler},
  author        = {Piccinelli, Luigi and Sakaridis, Christos and Yang, Yung-Hsu and Segu, Mattia and Li, Siyuan and Abbeloos, Wim and Van Gool, Luc},
  year          = {2025},
  eprint        = {2502.20110},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2502.20110}
}
```

