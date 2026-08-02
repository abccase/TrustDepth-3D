# TrustDepth-3D final audit

- Audit date: 2026-08-02 (Asia/Shanghai)
- Branch/starting HEAD: `agent/s0-environment` / `a368bfc5cd7991fd7919069b1d45c4d1b9785a82`
- Status: complete; M5 passes with the user GPU doctor receipt and all code, artifact, reproduction, and publication gates green.

## Verification summary

| Gate | Result | Evidence |
|---|---|---|
| Full tests | PASS | 422 passed, 0 failed in 10.46 s; `artifacts/logs/final-pytest.log` |
| Ruff | PASS | 0 findings; `artifacts/logs/final-ruff.log` |
| pip | PASS | no broken requirements |
| Patch format | PASS | `git diff --check` exit 0 |
| Frozen models | PASS | 14/14 hashes; manifest SHA `0bf58004e5e149e6e4d20d0f9b9a55cbf233f1fc00bee76fde45e592729b9d2b` |
| Final source | PASS | 97/97; manifest SHA `88556b6b1c4d11573967f048ada07acbfd86f3543bd30ac80ab67d418e06fee0` |
| Core artifacts | PASS | 13/13; manifest SHA `f4f6e9907027f633cd90cddcf27fc0d1ef0f0d387949aaceb9b8981408f45cc3` |
| Publication consistency | PASS | 3 documents and 31 README values verified from frozen inputs |
| Cached reproduction | PASS | 5/5 stages reused; exit 0; 1.09 s warm |
| Demo | PASS | 75.000000 s, H.264, 1920×1080, 30 fps, yuv420p; six visual checkpoints |
| User GPU doctor | PASS | exit 0; Python 3.11.15; PyTorch 2.13.0+cu130; CUDA runtime 13.0; NVIDIA GeForce RTX 3060 Laptop GPU; 5.65 GiB; UniDepth available; `artifacts/logs/final-doctor-user.log` |
| Agent sandbox doctor | EXPECTED ENV LIMIT | the sandbox exposes no CUDA device; this does not supersede the fresh user GPU receipt |
| Release artifacts | PASS | 48/48 required public artifacts verified by path, size, structure, and SHA-256 |

## Frozen data protocol

- Train: `freiburg1_desk`, `freiburg1_room`, `freiburg2_xyz`, `freiburg2_desk`.
- Validation: `freiburg1_360`, `freiburg2_desk_with_person`.
- Test: `freiburg3_long_office_household`, `freiburg3_sitting_static`, `freiburg3_walking_xyz`.
- Test remained sequence-disjoint and was used once under the frozen evaluation lock; all fit calls are guarded to accept only the train split.

## Main held-out metrics

- Proposed logistic macro AUROC/AUPRC/AUSE/ECE/Brier: `0.731466 / 0.410946 / 0.047523 / 0.080200 / 0.108237`.
- TTA-only macro AUROC/AUSE/ECE: `0.752411 / 0.047430 / 0.380799`; ranking is slightly better than proposed, while calibration is much worse.
- Proposed 80%-coverage 3D precision/recall/F-score: `0.486028 / 0.417299 / 0.434235`.
- Full-coverage depth remains exact: AbsRel `0.125357`, RMSE `0.699272 m`, δ1 `0.867178`, over 62,951,062 valid pixels.
- Reference RTX 3060 mean latency: base-L5 `44.337 ms`; TTA inference `174.603 ms`; feature/calibrator CPU `55.719 / 9.337 ms`.

## Limitations

- Quantitative evaluation is limited to indoor TUM RGB-D sequences.
- 3D fusion uses ground-truth intrinsics and poses.
- Four-pass TTA is several times slower than base inference.
- Calibration may degrade under sensor or domain shift.
- Dynamic World 2 lacks ground-truth depth here and is not quantitatively evaluated.

## Release and Git boundary

- The release manifest lists source identity, configuration, lightweight calibrators, metrics, selected figures, reports, and video.
- TUM raw data, `artifacts/cache/`, large point clouds, UniDepth weights, and Agent control files are excluded.
- Suggested user-only commit: `release: finalize reproducible TrustDepth-3D study`.
- Suggested optional user-only tag: `v0.1.0`.
- Git integration is performed only under the user's explicit final authorization; raw data, weights, caches, and Agent control files remain outside the commit.
