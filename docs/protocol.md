# TrustDepth-3D Frozen Protocol

This is the preregistered primary protocol.  It is a fixed analysis plan, not
a menu of post-hoc experimental choices.

## Data isolation and sampling

- Complete TUM RGB-D sequences are the split unit. The fixed split is debug:
  `freiburg1_xyz`; train: `freiburg1_desk`, `freiburg1_room`,
  `freiburg2_xyz`, `freiburg2_desk`; validation: `freiburg1_360`,
  `freiburg2_desk_with_person`; test: `freiburg3_long_office_household`,
  `freiburg3_sitting_static`, `freiburg3_walking_xyz`.
- The manifest rejects a sequence name duplicated across split keys. No frame
  from a sequence can cross a split boundary.
- Global seed: `20260727`. Frames are sampled at a fixed `0.5 s` interval.
  Training uses at most `4096` uniformly sampled valid pixels per frame.

## Valid pixels and labels

- A valid pixel has TUM GT depth in `[0.3, 8.0] m`, and an aligned UniDepth
  prediction that is finite and strictly positive. RGB/GT/prediction geometry
  must be aligned before this mask is applied.
- The primary bad-depth label is absolute log-depth error greater than
  `log(1.25)`. `log(1.10)` and `log(1.25^2)` are sensitivity analyses only;
  neither may be selected as the primary threshold on validation or test.
- There is no post-hoc selection of the primary threshold.

## Frozen features and inference variants

- Each frame has four TTA variants: base at level 5; horizontal flip at level
  5 restored to original coordinates; level 3; and level 7.
- The preregistered candidate features are, in this exact order: `raw_risk`,
  `raw_percentile`, `tta_log_std`, `rgb_grad`, `depth_log_grad`, `log_depth`.
  The Day 21 allowed deletion loop freezes the first three as the final main
  model input; the six-column table is retained for reproducible ablations.

## Evaluation geometry

- Evaluate risk coverages of `100/90/80/70/50%`, use 15 equal-frequency ECE
  bins, voxel size `0.02 m`, and point threshold `0.05 m`.
- Registered-depth reprojection always uses fixed intrinsics
  `(525, 525, 319.5, 239.5)`; sequence-specific RGB calibration is not mixed
  into registered-depth geometry without an explicitly registered remapping.

## M2 frozen evidence and decision

The M2 audit was run only on the frozen train and validation sequences. Raw
score orientation was inferred once from 2,125,824 sampled train pixels:
`direction_multiplier=+1`, Spearman rho `0.137998`. The validation table has
1,265,664 sampled pixels across 309 frames.

- Oriented raw-risk AUROC/AUPRC: `0.709231 / 0.216207`.
- Oriented raw-risk AURC/AUSE: `0.066319 / 0.037467`.
- Within-image raw-percentile AUROC/AUSE: `0.756460 / 0.034290`.
- Validation bad-depth prevalence: `0.047062`.
- Train-range min-max diagnostic pseudo-probability ECE/Brier:
  `0.046939 / 0.047002`.
- Maximum diagnostic reliability-bin gap: `0.232471`.

The min-max value is diagnostic only and is not a formal calibrated method.
Because raw confidence retains useful ranking while the diagnostic probability
departs from the ideal reliability curve, the preregistered M2 decision is
`CONTINUE_CALIBRATION`. `SHIFT_ROBUSTNESS` is not triggered. The test split
was not read, and the frozen split, threshold, model, depth predictions, TTA
protocol, and six-feature definition remain unchanged.

## M3 validation selection and frozen method

All method selection used only the frozen train and validation sequences. The
initial six-feature logistic model improved calibration but failed the
preregistered ranking-retention constraint: macro AUROC was `0.790895`, a
`0.031829` drop from the best non-learning baseline (`tta-only`, `0.822724`),
which exceeds the allowed `0.02`.

The sole permitted correction loop checked score direction, feature order and
train-only scaler provenance, then evaluated cumulative feature deletion. The
first three features (`raw_risk`, `raw_percentile`, `tta_log_std`) gave the best
learned ranking/selective result and are frozen. Its validation macro AUROC is
`0.819869`, ECE `0.038493`, Brier `0.058914`, and AUSE `0.032210`. Relative to
`tta-only`, the AUROC drop is `0.002855`; the 2000-sample sequence bootstrap
proposed-minus-baseline intervals are ECE `[-0.422672, -0.363886]` and AUSE
`[-0.003039, 0.002389]`. Thus calibration improves clearly, while the AUSE
difference is inconclusive.

The main model is locked by `artifacts/models/frozen-method.json`. It retains
the primary `log(1.25)` label and fixed probability/risk ordering protocol.
Train-only sensitivity models for `log(1.10)` and `log(1.25^2)` are locked by
`artifacts/models/sensitivity-registry.json`; validation was used only to
confirm finite outputs. No test sequence or test method comparison was read or
run before this freeze.
