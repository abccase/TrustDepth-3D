"""Build publication copy from frozen, machine-readable result artifacts."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

METHODS = (
    "raw-confidence",
    "raw-percentile",
    "tta-only",
    "isotonic-raw",
    "proposed-logistic",
)
REQUIRED_INPUTS = (
    "artifacts/metrics/test-methods.csv",
    "artifacts/metrics/test-pointclouds.csv",
    "artifacts/metrics/test-sensitivity.csv",
    "artifacts/metrics/runtime.csv",
    "artifacts/metrics/test-bootstrap.json",
    "artifacts/metrics/test-depth-invariance.json",
)


def _required_path(root: Path, relative: str) -> Path:
    path = root / relative
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"missing publication input: {relative}")
    return path


def _read_csv(root: Path, relative: str, columns: set[str]) -> pd.DataFrame:
    path = _required_path(root, relative)
    table = pd.read_csv(path)
    missing = columns - set(table.columns)
    if table.empty or missing:
        raise ValueError(f"publication input schema mismatch: {relative}: {sorted(missing)}")
    return table


def _read_json(root: Path, relative: str) -> dict[str, Any]:
    path = _required_path(root, relative)
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid publication JSON: {relative}") from exc
    if not isinstance(value, dict):
        raise TypeError(f"publication JSON must be an object: {relative}")
    return value


def _one_row(table: pd.DataFrame, *, source: str, **selectors: object) -> pd.Series:
    selected = table
    for column, value in selectors.items():
        if isinstance(value, float):
            selected = selected.loc[np.isclose(selected[column].astype(float), value)]
        else:
            selected = selected.loc[selected[column] == value]
    if len(selected) != 1:
        raise ValueError(f"expected one fixed row in {source}: {selectors}; found {len(selected)}")
    return selected.iloc[0]


def _finite_record(row: pd.Series, names: tuple[str, ...], *, source: str) -> dict[str, float]:
    values = {name: float(row[name]) for name in names}
    if not np.isfinite(tuple(values.values())).all():
        raise ValueError(f"non-finite publication metric in {source}")
    return values


def build_publication_context(root: Path) -> dict[str, Any]:
    """Select the preregistered publication rows from frozen artifacts."""
    root = root.resolve()
    for relative in REQUIRED_INPUTS:
        _required_path(root, relative)

    methods_table = _read_csv(
        root,
        REQUIRED_INPUTS[0],
        {"split", "method", "aggregation", "AUROC", "AUPRC", "AURC", "AUSE", "ECE", "Brier"},
    )
    methods: dict[str, dict[str, float]] = {}
    for method in METHODS:
        row = _one_row(
            methods_table,
            source=REQUIRED_INPUTS[0],
            split="test",
            method=method,
            aggregation="macro_mean",
        )
        methods[method] = _finite_record(
            row, ("AUROC", "AUPRC", "AURC", "AUSE", "ECE", "Brier"), source=REQUIRED_INPUTS[0]
        )

    point_table = _read_csv(
        root,
        REQUIRED_INPUTS[1],
        {"split", "aggregation", "method", "target_coverage", "precision", "recall", "fscore"},
    )
    pointcloud: dict[str, dict[str, float]] = {}
    for method in ("all-points", *METHODS):
        coverage = 1.0 if method == "all-points" else 0.8
        row = _one_row(
            point_table,
            source=REQUIRED_INPUTS[1],
            split="test",
            aggregation="macro_mean",
            method=method,
            target_coverage=coverage,
        )
        pointcloud[method] = {
            "coverage": coverage,
            **_finite_record(row, ("precision", "recall", "fscore"), source=REQUIRED_INPUTS[1]),
        }

    sensitivity_table = _read_csv(
        root,
        REQUIRED_INPUTS[2],
        {"experiment", "split", "method", "aggregation", "feature_count", "AUROC", "AUSE", "ECE"},
    )
    ablations: dict[str, dict[str, float]] = {}
    for number in range(1, 7):
        method = f"ablation-{number}"
        row = _one_row(
            sensitivity_table,
            source=REQUIRED_INPUTS[2],
            experiment="feature_ablation",
            split="test",
            method=method,
            aggregation="macro_mean",
        )
        values = _finite_record(row, ("feature_count", "AUROC", "AUSE", "ECE"), source=REQUIRED_INPUTS[2])
        if values["feature_count"] != number:
            raise ValueError(f"feature count mismatch for {method}")
        ablations[method] = values

    runtime_table = _read_csv(
        root,
        REQUIRED_INPUTS[3],
        {"variant", "resolution_level", "latency_ms", "peak_vram_mb", "cache_hit", "status"},
    )
    if runtime_table["cache_hit"].astype(bool).any() or set(runtime_table["status"]) != {"ok"}:
        raise ValueError("runtime publication rows must be uncached and successful")
    runtime: dict[str, dict[str, float]] = {}
    for variant in (
        "base-l3",
        "base-l5",
        "base-l7",
        "tta-v1",
        "tta-v1-feature-cpu",
        "tta-v1-calibrator-cpu",
    ):
        rows = runtime_table.loc[runtime_table["variant"] == variant]
        if len(rows) != 50:
            raise ValueError(f"runtime publication requires 50 rows for {variant}")
        latency = rows["latency_ms"].to_numpy(dtype=np.float64)
        peak = rows["peak_vram_mb"].to_numpy(dtype=np.float64)
        if not np.isfinite(latency).all() or not np.isfinite(peak).all():
            raise ValueError(f"non-finite runtime values for {variant}")
        runtime[variant] = {
            "mean_latency_ms": float(np.mean(latency)),
            "p50_latency_ms": float(np.percentile(latency, 50)),
            "p95_latency_ms": float(np.percentile(latency, 95)),
            "peak_vram_mb": float(np.max(peak)),
            "serial_fps": float(1000.0 * len(latency) / np.sum(latency)),
        }

    bootstrap = _read_json(root, REQUIRED_INPUTS[4])
    if bootstrap.get("baseline") != "tta-only" or bootstrap.get("proposed") != "proposed-logistic":
        raise ValueError("bootstrap comparison is not the frozen proposed-vs-TTA contract")
    try:
        bootstrap_metrics = {
            metric: {key: float(bootstrap["metrics"][metric][key]) for key in ("mean_difference", "ci95_lower", "ci95_upper")}
            for metric in ("AUSE", "ECE")
        }
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("bootstrap publication schema mismatch") from exc
    if not np.isfinite(
        [value for metric in bootstrap_metrics.values() for value in metric.values()]
    ).all():
        raise ValueError("bootstrap publication values must be finite")

    invariance = _read_json(root, REQUIRED_INPUTS[5])
    try:
        global_depth = invariance["base"]["__global__"]
        depth = {
            "abs_rel": float(global_depth["abs_rel"]),
            "rmse_m": float(global_depth["rmse_m"]),
            "delta1": float(global_depth["delta1"]),
            "frames": int(global_depth["frames"]),
            "valid_pixels": int(global_depth["valid_pixels"]),
            "exact_equal": bool(invariance["exact_equal"]),
        }
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("depth-invariance publication schema mismatch") from exc
    if not depth["exact_equal"] or depth["frames"] <= 0:
        raise ValueError("depth invariance is incomplete")

    return {
        "methods": methods,
        "pointcloud": pointcloud,
        "ablations": ablations,
        "runtime": runtime,
        "bootstrap": bootstrap_metrics,
        "depth": depth,
    }


def render_final_results(context: dict[str, Any]) -> str:
    """Render the canonical publication tables with explicit machine sources."""
    lines = [
        "# TrustDepth-3D final results",
        "",
        "This file is generated from frozen machine-readable artifacts. Values use test macro means across three held-out TUM RGB-D sequences unless stated otherwise.",
        "",
        "## 2D bad-depth ranking and calibration",
        "",
        "Source: `artifacts/metrics/test-methods.csv`, selector `split=test, aggregation=macro_mean`.",
        "",
        "| Method | AUROC ↑ | AUPRC ↑ | AURC ↓ | AUSE ↓ | ECE ↓ | Brier ↓ |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for method in METHODS:
        row = context["methods"][method]
        lines.append(
            f"| {method} | {row['AUROC']:.6f} | {row['AUPRC']:.6f} | {row['AURC']:.6f} | "
            f"{row['AUSE']:.6f} | {row['ECE']:.6f} | {row['Brier']:.6f} |"
        )
    lines.extend(
        [
            "",
            "TTA-only ranks errors slightly better than the proposed logistic model, while the proposed model has substantially lower ECE and Brier. The preregistered sequence bootstrap reports that the AUSE difference CI crosses zero and the ECE difference CI is entirely below zero.",
            "",
            "## 3D filtering at 80% target coverage",
            "",
            "Source: `artifacts/metrics/test-pointclouds.csv`, selector `split=test, aggregation=macro_mean, target_coverage=0.8`; the all-points reference uses coverage 1.0.",
            "",
            "| Method | Coverage | Precision ↑ | Recall ↑ | F-score ↑ |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for method in ("all-points", *METHODS):
        row = context["pointcloud"][method]
        lines.append(
            f"| {method} | {row['coverage']:.1f} | {row['precision']:.6f} | {row['recall']:.6f} | {row['fscore']:.6f} |"
        )
    lines.extend(
        [
            "",
            "## Frozen depth and runtime",
            "",
            "Source: `artifacts/metrics/test-depth-invariance.json`.",
            "",
            f"Depth is unchanged at 100% coverage over {context['depth']['frames']} frames: AbsRel `{context['depth']['abs_rel']:.6f}`, RMSE `{context['depth']['rmse_m']:.6f} m`, and δ1 `{context['depth']['delta1']:.6f}`.",
            "",
            "Source: `artifacts/metrics/runtime.csv`, using 50 uncached measured frames after five warm-ups.",
            "",
            "| Variant | Mean ms | P50 ms | P95 ms | Peak VRAM MiB | Serial FPS |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for variant, row in context["runtime"].items():
        lines.append(
            f"| {variant} | {row['mean_latency_ms']:.3f} | {row['p50_latency_ms']:.3f} | {row['p95_latency_ms']:.3f} | {row['peak_vram_mb']:.3f} | {row['serial_fps']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Feature ablation",
            "",
            "Source: `artifacts/metrics/test-sensitivity.csv`, selector `experiment=feature_ablation, split=test, aggregation=macro_mean`.",
            "",
            "| Features | AUROC ↑ | AUSE ↓ | ECE ↓ |",
            "|---:|---:|---:|---:|",
        ]
    )
    for row in context["ablations"].values():
        lines.append(
            f"| {int(row['feature_count'])} | {row['AUROC']:.6f} | {row['AUSE']:.6f} | {row['ECE']:.6f} |"
        )
    return "\n".join(lines) + "\n"


def render_technical_report(context: dict[str, Any]) -> str:
    """Render the English technical report with metrics injected from context."""
    proposed = context["methods"]["proposed-logistic"]
    tta = context["methods"]["tta-only"]
    point = context["pointcloud"]["proposed-logistic"]
    all_points = context["pointcloud"]["all-points"]
    base_runtime = context["runtime"]["base-l5"]
    tta_runtime = context["runtime"]["tta-v1"]
    feature_runtime = context["runtime"]["tta-v1-feature-cpu"]
    calibrator_runtime = context["runtime"]["tta-v1-calibrator-cpu"]
    bootstrap_ause = context["bootstrap"]["AUSE"]
    bootstrap_ece = context["bootstrap"]["ECE"]
    end_to_end = (
        tta_runtime["mean_latency_ms"]
        + feature_runtime["mean_latency_ms"]
        + calibrator_runtime["mean_latency_ms"]
    )
    text = f"""# TrustDepth-3D: Calibrating Image-Relative Monocular Depth Confidence for Reliable 3D Filtering

## Abstract

Monocular metric-depth foundation models make dense geometry accessible from a single RGB image, but downstream 3D systems also need to know which predictions should be trusted. UniDepthV2 exposes a confidence output described by its authors as estimated scale-invariant log error and explicitly scoped to relative ranking within one input. TrustDepth-3D asks whether that image-relative signal can be converted, without retraining the backbone, into a probability that a pixel exceeds a fixed bad-depth threshold across frames. The method freezes UniDepthV2, combines raw confidence, within-frame percentile, test-time-augmentation disagreement, RGB gradient, predicted-depth gradient, and log depth, and fits a train-only logistic calibrator. Evaluation uses sequence-disjoint train, validation, and test partitions of the TUM RGB-D benchmark. On three held-out test sequences, the proposed method obtains a macro AUROC of `{proposed['AUROC']:.6f}`, ECE of `{proposed['ECE']:.6f}`, and Brier score of `{proposed['Brier']:.6f}`. At 80% target point coverage it obtains a macro 3D precision of `{point['precision']:.6f}` and F-score of `{point['fscore']:.6f}`. TTA-only has slightly stronger ranking, with AUSE `{tta['AUSE']:.6f}` versus `{proposed['AUSE']:.6f}`; the sequence-bootstrap AUSE interval crosses zero, so this study does not claim a ranking improvement. The calibrated model instead provides a large probability-calibration gain over TTA-only. The main limitations are the small indoor benchmark, ground-truth poses and intrinsics in 3D fusion, four-pass TTA cost, and possible domain shift.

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
"""
    method_lines = []
    for method in METHODS:
        row = context["methods"][method]
        method_lines.append(
            f"| {method} | {row['AUROC']:.6f} | {row['AUPRC']:.6f} | {row['AUSE']:.6f} | {row['ECE']:.6f} | {row['Brier']:.6f} |"
        )
    text += "\n".join(method_lines)
    text += f"""

The proposed logistic method improves probability calibration over raw confidence and TTA-only. It records ECE `{proposed['ECE']:.6f}` compared with `{tta['ECE']:.6f}` for TTA-only. The proposed Brier score is `{proposed['Brier']:.6f}` compared with `{tta['Brier']:.6f}`. Ranking is mixed: TTA-only has macro AUROC `{tta['AUROC']:.6f}` and AUSE `{tta['AUSE']:.6f}`, while proposed has `{proposed['AUROC']:.6f}` and `{proposed['AUSE']:.6f}`. The 2,000-sample whole-sequence bootstrap gives proposed-minus-TTA AUSE `{bootstrap_ause['mean_difference']:+.6f}` with 95% interval `[{bootstrap_ause['ci95_lower']:+.6f}, {bootstrap_ause['ci95_upper']:+.6f}]`, which crosses zero. The ECE difference is `{bootstrap_ece['mean_difference']:+.6f}` with interval `[{bootstrap_ece['ci95_lower']:+.6f}, {bootstrap_ece['ci95_upper']:+.6f}]`, entirely below zero. This supports a calibration improvement, not a ranking-improvement claim.

![Proposed reliability and risk-coverage curves](../../artifacts/figures/day21/test-methods/proposed-logistic/pooled.png)

Source: `artifacts/metrics/test-pointclouds.csv`, macro rows at 80% target coverage, with all-points at 100%.

| Method | Coverage | Precision ↑ | Recall ↑ | F-score ↑ |
|---|---:|---:|---:|---:|
| all-points | 1.0 | {all_points['precision']:.6f} | {all_points['recall']:.6f} | {all_points['fscore']:.6f} |
| proposed-logistic | 0.8 | {point['precision']:.6f} | {point['recall']:.6f} | {point['fscore']:.6f} |

At 80% target coverage, proposed filtering raises macro precision from `{all_points['precision']:.6f}` to `{point['precision']:.6f}` and lowers recall from `{all_points['recall']:.6f}` to `{point['recall']:.6f}`. Its F-score is `{point['fscore']:.6f}` versus `{all_points['fscore']:.6f}` for all points. This is a mixed but useful engineering result: risk-based filtering removes many outlying voxels, but no filtering method can avoid the geometric recall cost of discarding observations.

![3D precision/recall versus coverage](../../artifacts/figures/day25/macro-precision-recall-coverage.png)

The frozen depth stream confirms that scoring does not alter depth. At 100% coverage, base and proposed values are exactly equal over {context['depth']['valid_pixels']:,} valid pixels and {context['depth']['frames']} frames. Global depth metrics are AbsRel `{context['depth']['abs_rel']:.6f}`, RMSE `{context['depth']['rmse_m']:.6f} m`, and δ1 `{context['depth']['delta1']:.6f}`.

Feature ablation shows that the first two within-frame confidence features alone are insufficient for the final ranking gain; adding TTA log standard deviation produces the largest broad change. Later spatial and depth-context features give smaller, non-monotonic changes, which is why validation froze the three-feature model rather than selecting the test-best variant.

![Feature ablation](../../artifacts/figures/day26/feature-ablation.png)

Runtime is measured on the same 50 frames after five unrecorded warm-ups per fresh process, with cache hits forbidden. Base level 5 averages `{base_runtime['mean_latency_ms']:.3f} ms`, while the four-pass TTA inference averages `{tta_runtime['mean_latency_ms']:.3f} ms`. Feature construction and calibration add `{feature_runtime['mean_latency_ms']:.3f} ms` and `{calibrator_runtime['mean_latency_ms']:.3f} ms`, respectively, for a measured serial total of `{end_to_end:.3f} ms` per frame. Peak recorded TTA VRAM is `{tta_runtime['peak_vram_mb']:.3f} MiB` on the reference RTX 3060 Laptop GPU. The method is therefore suitable for offline filtering in this implementation, not a real-time claim.

Failure cases are selected numerically by per-frame proposed-minus-raw AUSE: three strongest improvements, two nearest ties, and three strongest regressions. The regressions remain in the report. Visual labels such as depth boundary, textureless region, motion blur, or TTA pseudo-consistency describe co-occurrence only and are not causal annotations.

![Strongest retained regression](../../artifacts/figures/day27/failure-cases/08-regression-freiburg3_long_office_household-1341848052.914694071.png)

## Limitations and Conclusion

The evaluation covers only nine quantitative train/validation/test sequences from one indoor RGB-D benchmark. Three held-out test sequences are enough to expose sequence variation, but not enough to establish broad generalization. The calibrated probabilities may shift under new sensors, outdoor scenes, weather, reflective materials, or a different upstream checkpoint. Additional datasets would require a new preregistered protocol rather than interpreting these TUM numbers as universal.

The 3D experiment uses ground-truth intrinsics and camera poses. This isolates depth-confidence filtering from tracking drift, but it does not represent a complete autonomous SLAM stack. Point-cloud precision and recall also depend on the fixed 2 cm voxel size and 5 cm correspondence threshold. Coverage results are reported absolutely under those settings; they should not be extrapolated to arbitrary reconstruction resolutions.

TTA is computationally expensive because it requires four UniDepth passes plus CPU feature construction. The measured serial pipeline is several times slower than base inference. The cache and stage-manifest design makes offline studies reproducible, but does not remove deployment cost. Future work could test whether a learned single-pass proxy reproduces TTA disagreement, but that would be a different training claim and is outside this frozen-backbone study.

The method also inherits upstream failure modes. A set of perturbations can agree while being jointly wrong, so low TTA variation is not proof of accurate depth. The logistic model is shallow and intentionally interpretable, but its probabilities are only calibrated for the training distribution and label definition. Recalibration would be required when the sensor, model, or bad-depth threshold changes.

Within those limits, TrustDepth-3D demonstrates a useful distinction. UniDepthV2 raw confidence already carries error-ranking information, but its official semantics do not provide a cross-frame probability. A small train-only layer can substantially improve probability calibration and can reject point-cloud outliers without changing the foundation model or depth values. The held-out result is deliberately mixed: TTA-only remains the stronger ranker by the reported macro metrics, while proposed logistic probabilities are much better calibrated and offer a favorable precision/recall trade in filtered 3D fusion. That measured boundary is the main result.
"""
    return text


def write_technical_report(root: Path, output_path: Path) -> Path:
    """Atomically write the technical report from frozen inputs."""
    rendered = render_technical_report(build_publication_context(root))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=f".{output_path.name}.tmp-", dir=output_path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(rendered)
        os.replace(temporary, output_path)
    finally:
        temporary.unlink(missing_ok=True)
    return output_path


def verify_publication_consistency(root: Path) -> dict[str, int]:
    """Verify generated documents and the README's frozen headline values."""
    root = root.resolve()
    context = build_publication_context(root)
    final_path = _required_path(root, "artifacts/reports/final-results.md")
    report_path = _required_path(root, "docs/report/trustdepth3d_report.md")
    readme_path = _required_path(root, "README.md")
    if final_path.read_text(encoding="utf-8") != render_final_results(context):
        raise ValueError("final-results content mismatch")
    if report_path.read_text(encoding="utf-8") != render_technical_report(context):
        raise ValueError("technical report content mismatch")
    readme = readme_path.read_text(encoding="utf-8")
    contribution = (
        "TrustDepth-3D converts UniDepthV2's image-relative confidence into cross-frame "
        "bad-depth probabilities and uses them to reject unreliable 3D points without "
        "retraining the foundation model."
    )
    if contribution not in readme:
        raise ValueError("README contribution mismatch")
    expected: set[str] = set()
    for method in METHODS:
        row = context["methods"][method]
        expected.update(f"{row[name]:.6f}" for name in ("AUROC", "AUSE", "ECE", "Brier"))
    for method in ("all-points", "proposed-logistic"):
        row = context["pointcloud"][method]
        expected.update(f"{row[name]:.6f}" for name in ("precision", "recall", "fscore"))
    expected.update(
        {
            f"{context['depth']['abs_rel']:.6f}",
            f"{context['depth']['rmse_m']:.6f}",
            f"{context['depth']['delta1']:.6f}",
            f"{context['runtime']['base-l5']['mean_latency_ms']:.3f}",
            f"{context['runtime']['tta-v1']['mean_latency_ms']:.3f}",
        }
    )
    missing = sorted(value for value in expected if value not in readme)
    if missing:
        raise ValueError("README metric mismatch: " + ", ".join(missing))
    return {"documents": 3, "readme_values": len(expected)}


def render_email_summary(context: dict[str, Any]) -> str:
    """Render the 120–160 word research-introduction project summary."""
    proposed = context["methods"]["proposed-logistic"]
    tta = context["methods"]["tta-only"]
    point = context["pointcloud"]["proposed-logistic"]
    return f"""# Email project summary

I built TrustDepth-3D to study a practical reliability gap in monocular metric depth: UniDepthV2 confidence ranks pixels within one image, but it is not an absolute probability that can be compared across frames. I kept the foundation model and depth predictions frozen, designed six ground-truth-free pixel features, and fitted a train-only logistic calibrator that estimates bad-depth probability. On three held-out TUM RGB-D sequences, the proposed method achieved macro AUROC `{proposed['AUROC']:.6f}`, ECE `{proposed['ECE']:.6f}`, and Brier score `{proposed['Brier']:.6f}`. At 80% point coverage, it reached 3D precision `{point['precision']:.6f}` and F-score `{point['fscore']:.6f}`. I also retained the negative result: TTA-only had slightly better AUSE (`{tta['AUSE']:.6f}` versus `{proposed['AUSE']:.6f}`), while the calibrated model produced much better probability estimates. The project includes leakage-safe sequence splits, frozen hashes, one-command reproduction, 2D/3D evaluation, runtime and ablation studies, ranked failure cases, and a 75-second demo. This work connects uncertainty calibration with trustworthy geometric perception and reproducible 3D vision research.
"""


def write_email_summary(root: Path, output_path: Path) -> Path:
    """Atomically write the email summary from frozen inputs."""
    rendered = render_email_summary(build_publication_context(root))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=f".{output_path.name}.tmp-", dir=output_path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(rendered)
        os.replace(temporary, output_path)
    finally:
        temporary.unlink(missing_ok=True)
    return output_path


def write_final_results(root: Path, output_path: Path) -> Path:
    """Atomically write canonical final-results Markdown from frozen inputs."""
    rendered = render_final_results(build_publication_context(root))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=f".{output_path.name}.tmp-", dir=output_path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(rendered)
        os.replace(temporary, output_path)
    finally:
        temporary.unlink(missing_ok=True)
    return output_path
