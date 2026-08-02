import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import typer
from PIL import Image

from trustdepth3d.config import ProjectConfig
from trustdepth3d.data.manifest import load_manifest, validate_sequence
from trustdepth3d.data.sampling import sample_by_time
from trustdepth3d.data.tum import TUMSequence
from trustdepth3d.features.pixel_features import FEATURE_NAMES
from trustdepth3d.features.tta import TTA_NAMES
from trustdepth3d.metrics.detection import (
    _validate_detection_artifact_paths,
    audit_detection_index,
    audit_labels_index,
)
from trustdepth3d.metrics.selective import (
    audit_confidence_index,
    validate_confidence_artifact_paths,
)
from trustdepth3d.models.unidepth_adapter import UniDepthAdapter
from trustdepth3d.pipelines.artifact_manifest import verify_artifact_manifest
from trustdepth3d.pipelines.build_table import (
    build_feature_table_from_cache,
    build_raw_table_from_cache,
    check_feature_table,
)
from trustdepth3d.pipelines.evaluate import (
    evaluate_ablations,
    evaluate_table_path,
    frozen_evaluation_lock,
    load_frozen_scorer_registry,
)
from trustdepth3d.pipelines.fit import (
    fit_isotonic_table,
    fit_logistic_table,
    fit_sensitivity_models,
    sha256_file,
)
from trustdepth3d.pipelines.infer import (
    evaluate_depth_index,
    run_index_inference,
    summarize_base_cache,
    summarize_tta_cache,
)
from trustdepth3d.pipelines.milestone import generate_m2_report
from trustdepth3d.pipelines.publication import write_final_results, write_technical_report
from trustdepth3d.pipelines.raw_audit import audit_raw_table
from trustdepth3d.pipelines.reconstruct import (
    evaluate_pointcloud_directory,
    reconstruct_sequence_from_index,
    reconstruct_split_from_index,
)
from trustdepth3d.pipelines.report import (
    RUNTIME_COLUMNS,
    benchmark_runtime,
    save_runtime_table,
    summarize_runtime,
    write_engineering_report,
)
from trustdepth3d.pipelines.tta_audit import audit_tta_index

app = typer.Typer(help="TrustDepth-3D reliability calibration toolkit")
CONFIG_OPTION = typer.Option(..., help="Path to the frozen project configuration.")
IMAGE_OPTION = typer.Option(..., help="Path to one RGB image.")
INTRINSICS_OPTION = typer.Option(..., help="Path to a 3x3 intrinsics .npy file.")
OUTPUT_OPTION = typer.Option(..., help="Directory for normalized prediction artifacts.")
RESOLUTION_LEVEL_OPTION = typer.Option(..., help="UniDepth resolution level in [0, 9].")
INFER_CONFIG_OPTION = typer.Option(
    Path("configs/base.yaml"), help="Path to the frozen configuration."
)
RAW_TUM_ROOT_OPTION = typer.Option(Path("data/raw/tum"), help="TUM raw-data root.")
SEQUENCE_ROOT_OPTION = typer.Option(..., help="TUM sequence root containing metadata files.")
INDEX_OUTPUT_OPTION = typer.Option(..., help="Output JSONL index path.")
SAMPLE_CONFIG_OPTION = typer.Option(Path("configs/base.yaml"), help="Frozen project configuration.")
SAMPLE_MANIFEST_OPTION = typer.Option(
    Path("configs/splits/tum_rgbd.yaml"), help="Frozen split manifest."
)
SAMPLED_INDEX_OPTION = typer.Option(None, help="Sampled JSONL index; defaults to the frozen split path.")
CACHE_ROOT_OPTION = typer.Option(Path("artifacts/cache"), help="Inference cache root.")
FAILURE_JSONL_OPTION = typer.Option(None, help="Per-frame inference failure JSONL path.")
UPSTREAM_SHA_OPTION = typer.Option(
    Path("artifacts/env/unidepth-commit.txt"), help="Pinned UniDepth commit file."
)
DEPTH_OUTPUT_OPTION = typer.Option(..., help="Machine-readable depth metrics JSON.")
FIGURES_ROOT_OPTION = typer.Option(Path("artifacts/figures/day07"), help="Fixed-range figure root.")
LABEL_OUTPUT_OPTION = typer.Option(..., help="Machine-readable label audit JSON.")
LABEL_FIGURES_ROOT_OPTION = typer.Option(
    Path("artifacts/figures/day08"), help="Label figure root."
)
DETECTION_OUTPUT_OPTION = typer.Option(..., help="Machine-readable raw detection audit JSON.")
DETECTION_FIGURE_OPTION = typer.Option(
    Path("artifacts/figures/day09/debug-only-detection-boxplots.png"),
    help="Debug-only raw/percentile detection boxplot path.",
)
CONFIDENCE_OUTPUT_OPTION = typer.Option(
    Path("artifacts/metrics/debug-confidence-audit.json"), help="Debug-only selective audit JSON path."
)
CONFIDENCE_FIGURE_OPTION = typer.Option(
    Path("artifacts/figures/day11/debug-only-sparsification.png"),
    help="Debug-only random/raw/percentile/oracle sparsification plot path.",
)
CACHE_SUMMARY_OUTPUT_OPTION = typer.Option(..., help="Machine-readable cache summary JSON.")
TABLE_OUTPUT_OPTION = typer.Option(..., help="Output Parquet table path.")
DIRECTION_OPTION = typer.Option(None, help="Frozen train-only raw direction JSON.")
TABLE_CHECK_ARGUMENT = typer.Argument(..., help="Feature Parquet to validate.")
TABLE_SCHEMA_ARGUMENT = typer.Argument(..., help="Feature Parquet to inspect.")
RAW_TABLE_OPTION = typer.Option(None, help="Raw-feature Parquet for cross-image audit.")
METRICS_OUTPUT_OPTION = typer.Option(None, help="Optional machine-readable metrics JSON.")
MILESTONE_OUTPUT_OPTION = typer.Option(..., help="Milestone report Markdown path.")
TTA_AUDIT_OUTPUT_OPTION = typer.Option(..., help="Machine-readable TTA audit JSON path.")
TTA_AUDIT_FIGURES_OPTION = typer.Option(
    Path("artifacts/figures/day15-17"), help="Fixed-scale flip and feature figure root."
)
TTA_AUDIT_DIRECTION_OPTION = typer.Option(..., help="Frozen train-only raw direction JSON.")
TTA_AUDIT_LIMIT_OPTION = typer.Option(3, min=1, help="Leading debug frames to audit.")
REPORT_METRICS_2D_OPTION = typer.Option(
    Path("artifacts/metrics/test-methods.csv"), help="Frozen 2D metrics CSV."
)
REPORT_METRICS_3D_OPTION = typer.Option(
    Path("artifacts/metrics/test-pointclouds.csv"), help="Frozen 3D metrics CSV."
)
REPORT_SENSITIVITY_OPTION = typer.Option(
    Path("artifacts/metrics/test-sensitivity.csv"), help="Frozen sensitivity CSV."
)
REPORT_RUNTIME_OPTION = typer.Option(
    Path("artifacts/metrics/runtime.csv"), help="Fresh-process runtime CSV."
)
REPORT_FAILURE_CASES_OPTION = typer.Option(
    Path("artifacts/metrics/failure-case-analysis.csv"),
    help="Deterministically ranked failure-case analysis CSV.",
)
REPORT_OUTPUT_OPTION = typer.Option(
    Path("artifacts/reports/failure-cases.md"), help="Engineering report Markdown."
)
BENCHMARK_VARIANT_OPTION = typer.Option(
    ..., help="One fresh-process configuration: base-l3, base-l5, base-l7, or tta-v1."
)
BENCHMARK_LEVEL_OPTION = typer.Option(..., min=0, max=9)
BENCHMARK_OUTPUT_OPTION = typer.Option(
    ..., help="Runtime CSV shard for this configuration."
)
BENCHMARK_INDEX_OPTION = typer.Option(
    Path("data/indexes/test-sampled.jsonl"), help="Fixed benchmark index JSONL."
)
BENCHMARK_FROZEN_OPTION = typer.Option(
    Path("artifacts/models/frozen-method.json"), help="Frozen proposed method registry."
)
BENCHMARK_MODELS_OPTION = typer.Option(
    Path("artifacts/models"), help="Frozen model artifact directory."
)
BENCHMARK_DIRECTION_OPTION = typer.Option(
    Path("artifacts/models/raw-direction.json"), help="Train-only raw-risk direction."
)
RUNTIME_INPUTS_ARGUMENT = typer.Argument(..., help="Four runtime CSV shards.")
RUNTIME_OUTPUT_OPTION = typer.Option(
    Path("artifacts/metrics/runtime.csv"), help="Combined exact-schema runtime CSV."
)
TRAIN_TABLE_OPTION = typer.Option(..., help="Train-only frozen feature Parquet path.")
MODEL_OUTPUT_OPTION = typer.Option(..., help="Serialized calibrated model path.")
FIT_METRICS_OUTPUT_OPTION = typer.Option(..., help="Train-only fit metrics JSON path.")
EVALUATION_TABLE_OPTION = typer.Option(..., help="Frozen feature table to evaluate.")
MODELS_DIR_OPTION = typer.Option(..., help="Directory containing frozen scorer artifacts.")
EVALUATION_OUTPUT_OPTION = typer.Option(..., help="Method comparison CSV path.")
FROZEN_METHOD_OPTION = typer.Option(
    Path("artifacts/models/frozen-method.json"), help="Frozen method registry JSON."
)
MODEL_MANIFEST_OPTION = typer.Option(
    Path("artifacts/metrics/pre-test-model-sha256.txt"),
    help="Frozen pre-test model SHA manifest.",
)
SOURCE_MANIFEST_OPTION = typer.Option(
    Path("artifacts/metrics/pre-test-source-snapshot.sha256"),
    help="Frozen pre-test source SHA manifest.",
)
ABLATION_OUTPUT_OPTION = typer.Option(..., help="Validation ablation CSV path.")
ABLATION_MODELS_OPTION = typer.Option(..., help="Directory for refitted ablation models.")
VALIDATION_TABLE_OPTION = typer.Option(..., help="Validation feature Parquet path.")
PROPOSED_MODEL_OPTION = typer.Option(None, help="Optional corrected proposed model artifact.")
EVALUATION_FIGURES_OPTION = typer.Option(
    Path("artifacts/figures/day21"), help="Reliability figure root."
)
RAW_TRAIN_TABLE_OPTION = typer.Option(..., help="Aligned train raw-feature Parquet path.")
SENSITIVITY_REGISTRY_OPTION = typer.Option(..., help="Sensitivity registry JSON path.")
RECONSTRUCTION_SEQUENCE_OPTION = typer.Option(None, help="Frozen sampled sequence name.")
RECONSTRUCTION_METHOD_OPTION = typer.Option(None, help="Single reconstruction method.")
RECONSTRUCTION_COVERAGE_OPTION = typer.Option(None, help="Single retained point coverage.")
RECONSTRUCTION_OUTPUT_OPTION = typer.Option(None, help="Single output world RGB PLY path.")
RECONSTRUCTION_INDEX_OPTION = typer.Option(
    Path("data/indexes/test-sampled.jsonl"), help="Frozen sampled JSONL index."
)
RECONSTRUCTION_SPLIT_OPTION = typer.Option(None, help="Frozen split for batch reconstruction.")
RECONSTRUCTION_METHODS_OPTION = typer.Option(None, help="Comma-separated batch methods.")
RECONSTRUCTION_COVERAGES_OPTION = typer.Option(None, help="Comma-separated batch coverages.")
RECONSTRUCTION_OUTPUT_DIR_OPTION = typer.Option(None, help="Batch point-cloud output root.")
RECONSTRUCTION_MODELS_DIR_OPTION = typer.Option(
    Path("artifacts/models"), help="Frozen scorer artifact directory."
)
RECONSTRUCTION_DIRECTION_OPTION = typer.Option(
    Path("artifacts/models/raw-direction.json"), help="Frozen train-only direction JSON."
)
POINTCLOUD_DIR_OPTION = typer.Option(..., help="Reconstructed point-cloud root.")
POINTCLOUD_SPLIT_OPTION = typer.Option(..., help="Frozen point-cloud split.")
POINTCLOUD_THRESHOLD_OPTION = typer.Option(..., help="Nearest-neighbour threshold in metres.")
POINTCLOUD_METRICS_OUTPUT_OPTION = typer.Option(..., help="Point-cloud metrics CSV path.")
POINTCLOUD_FIGURES_OPTION = typer.Option(
    Path("artifacts/figures/day25"), help="Point-cloud coverage figure root."
)
PUBLICATION_ROOT_OPTION = typer.Option(Path("."), help="TrustDepth-3D repository root.")
PUBLICATION_OUTPUT_OPTION = typer.Option(
    Path("artifacts/reports/final-results.md"),
    help="Canonical final-results Markdown output.",
)
PUBLICATION_REPORT_OPTION = typer.Option(
    Path("docs/report/trustdepth3d_report.md"),
    help="English technical report Markdown output.",
)
ARTIFACT_MANIFEST_OPTION = typer.Option(
    Path("artifacts/reports/artifact-manifest.json"),
    help="Existing release artifact manifest to verify.",
)
ARTIFACT_ROOT_OPTION = typer.Option(Path("."), help="TrustDepth-3D repository root.")


@app.callback()
def main() -> None:
    pass


@app.command()
def version() -> None:
    from trustdepth3d import __version__

    typer.echo(__version__)


@app.command()
def doctor(config: Path = CONFIG_OPTION) -> None:
    """Report the required inference environment and configuration status."""
    try:
        import torch
    except ImportError as exc:
        typer.echo(f"PyTorch unavailable: {exc}")
        raise typer.Exit(code=1) from exc

    python_version = platform.python_version()
    typer.echo(f"Python: {python_version}")
    if not python_version.startswith("3.11."):
        typer.echo(f"Python 3.11 required; found {python_version}")
        raise typer.Exit(code=1)

    typer.echo(f"PyTorch: {torch.__version__}")
    typer.echo(f"CUDA runtime: {torch.version.cuda}")

    if not torch.cuda.is_available():
        typer.echo("GPU: CUDA unavailable")
        raise typer.Exit(code=1)

    typer.echo(f"GPU: {torch.cuda.get_device_name(0)}")
    total_vram_gib = torch.cuda.get_device_properties(0).total_memory / 1024**3
    typer.echo(f"total VRAM: {total_vram_gib:.2f} GiB")

    try:
        import unidepth  # noqa: F401
    except ImportError as exc:
        typer.echo(f"UniDepth import: unavailable ({exc})")
        raise typer.Exit(code=1) from exc

    typer.echo("UniDepth import: available")
    ProjectConfig.load(config)
    typer.echo(f"config path: {config}")


@app.command("infer-one")
def infer_one(
    image: Path = IMAGE_OPTION,
    intrinsics: Path = INTRINSICS_OPTION,
    output: Path = OUTPUT_OPTION,
    resolution_level: int = RESOLUTION_LEVEL_OPTION,
    config: Path = INFER_CONFIG_OPTION,
) -> None:
    """Run frozen UniDepthV2 inference for one RGB image."""
    project_config = ProjectConfig.load(config)
    with Image.open(image) as opened_image:
        rgb_uint8 = np.asarray(opened_image.convert("RGB"), dtype=np.uint8)
    intrinsics_matrix = np.load(intrinsics)
    adapter = UniDepthAdapter(
        repo_id=project_config.model.repo_id,
        device=project_config.device,
        dtype=project_config.model.dtype,
    )
    prediction = adapter.predict(rgb_uint8, intrinsics_matrix, resolution_level)

    output.mkdir(parents=True, exist_ok=True)
    np.save(output / "depth.npy", prediction.depth_m)
    np.save(output / "raw_confidence.npy", prediction.raw_confidence)
    np.save(output / "points.npy", prediction.points_camera_m)
    np.save(output / "intrinsics.npy", prediction.intrinsics)
    metadata = {
        "depth_shape": list(prediction.depth_m.shape),
        "depth_dtype": str(prediction.depth_m.dtype),
        "raw_confidence_shape": list(prediction.raw_confidence.shape),
        "raw_confidence_dtype": str(prediction.raw_confidence.dtype),
        "points_shape": list(prediction.points_camera_m.shape),
        "points_dtype": str(prediction.points_camera_m.dtype),
        "intrinsics_shape": list(prediction.intrinsics.shape),
        "intrinsics_dtype": str(prediction.intrinsics.dtype),
        "latency_ms": prediction.latency_ms,
        "peak_vram_mb": prediction.peak_vram_mb,
    }
    (output / "meta.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    typer.echo(f"Wrote normalized prediction artifacts to {output}")


@app.command("infer")
def infer(
    split: str = typer.Option(..., help="Frozen split name."),
    variant: str = typer.Option(..., help="Frozen inference variant: base, flip-l5, or tta-v1."),
    limit: int | None = typer.Option(None, min=1, help="Optional leading-frame smoke limit."),
    resume: bool = typer.Option(
        False,
        "--resume/--no-resume",
        help="Reuse complete cache entries and replace incomplete entries.",
    ),
    index: Path | None = SAMPLED_INDEX_OPTION,
    cache_root: Path = CACHE_ROOT_OPTION,
    failure_jsonl: Path | None = FAILURE_JSONL_OPTION,
    upstream_sha_file: Path = UPSTREAM_SHA_OPTION,
    config: Path = INFER_CONFIG_OPTION,
) -> None:
    """Run or exactly reuse a frozen aligned inference variant for a sampled split."""
    if variant not in {"base", "flip-l5", "tta-v1"}:
        raise typer.BadParameter(
            "variant must be base, flip-l5, or tta-v1", param_hint="--variant"
        )
    project_config = ProjectConfig.load(config)
    index_path = index or Path(f"data/indexes/{split}-sampled.jsonl")
    failures = failure_jsonl or Path(f"artifacts/logs/infer-{split}-{variant}-failures.jsonl")
    upstream_sha = upstream_sha_file.read_text(encoding="utf-8").strip()
    if not upstream_sha:
        raise typer.BadParameter("pinned upstream SHA file is empty", param_hint="--upstream-sha-file")
    try:
        rows = [json.loads(line) for line in index_path.read_text(encoding="utf-8").splitlines()]
        if any(not isinstance(row, dict) or row.get("split") != split for row in rows):
            raise ValueError("sampled index split/schema mismatch")
        if limit is not None:
            rows = rows[:limit]
        result = run_index_inference(
            rows=rows,
            cache_root=cache_root,
            upstream_sha=upstream_sha,
            repo_id=project_config.model.repo_id,
            resolution_level=project_config.model.base_resolution_level,
            dtype=project_config.model.dtype,
            adapter_factory=lambda: UniDepthAdapter(
                repo_id=project_config.model.repo_id,
                device=project_config.device,
                dtype=project_config.model.dtype,
            ),
            failure_jsonl=failures,
            variant=variant,
            resume=resume,
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        typer.echo(f"infer preflight failed: {exc}")
        raise typer.Exit(code=1) from exc
    latencies = [float(item["latency_ms"]) for item in result.frame_results]
    mean_latency = float(np.mean(latencies)) if latencies else 0.0
    p95_latency = float(np.percentile(latencies, 95)) if latencies else 0.0
    peak_vram = max((float(item["peak_vram_mb"]) for item in result.frame_results), default=0.0)
    rate = result.succeeded / result.total if result.total else 0.0
    typer.echo(
        f"total={result.total} succeeded={result.succeeded} reused={result.reused} "
        f"failed={result.failed} success_rate={rate:.3f} mean_latency_ms={mean_latency:.3f} "
        f"p95_latency_ms={p95_latency:.3f} peak_vram_mb={peak_vram:.3f}"
    )
    if variant == "tta-v1" and result.frame_results:
        variant_means: list[str] = []
        for name in TTA_NAMES:
            values = [
                float(item["variant_latencies_ms"][name])  # type: ignore[index]
                for item in result.frame_results
                if "variant_latencies_ms" in item
            ]
            if values:
                variant_means.append(f"{name}:{np.mean(values):.3f}")
        if variant_means:
            typer.echo(f"variant_mean_latency_ms={','.join(variant_means)}")
    if result.exit_code:
        raise typer.Exit(code=result.exit_code)


@app.command("evaluate-depth")
def evaluate_depth(
    split: str = typer.Option(..., help="Frozen split name."),
    variant: str = typer.Option(..., help="Only 'base' is available on Day 7."),
    output: Path = DEPTH_OUTPUT_OPTION,
    index: Path | None = SAMPLED_INDEX_OPTION,
    cache_root: Path = CACHE_ROOT_OPTION,
    figures_root: Path = FIGURES_ROOT_OPTION,
    upstream_sha_file: Path = UPSTREAM_SHA_OPTION,
    config: Path = INFER_CONFIG_OPTION,
) -> None:
    """Evaluate cached frozen predictions against TUM GT in metres."""
    if variant != "base":
        raise typer.BadParameter("only variant=base is implemented on Day 7", param_hint="--variant")
    project_config = ProjectConfig.load(config)
    upstream_sha = upstream_sha_file.read_text(encoding="utf-8").strip()
    try:
        result = evaluate_depth_index(
            index or Path(f"data/indexes/{split}-sampled.jsonl"), cache_root, upstream_sha,
            project_config.model.repo_id, project_config.model.base_resolution_level,
            project_config.model.dtype, output, figures_root, split, variant,
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        typer.echo(f"evaluate-depth preflight failed: {exc}")
        raise typer.Exit(code=1) from exc
    typer.echo(f"succeeded={result.succeeded} failed={result.failed} output={output}")
    if result.exit_code:
        raise typer.Exit(code=result.exit_code)


@app.command("cache-summary")
def cache_summary(
    splits: str = typer.Option(..., help="Comma-separated frozen split names."),
    variant: str = typer.Option("base", help="Frozen cache variant: base or tta-v1."),
    output: Path = CACHE_SUMMARY_OUTPUT_OPTION,
    cache_root: Path = CACHE_ROOT_OPTION,
    upstream_sha_file: Path = UPSTREAM_SHA_OPTION,
    config: Path = INFER_CONFIG_OPTION,
) -> None:
    """Validate every expected exact-key base cache entry for frozen sampled splits."""
    names = [name.strip() for name in splits.split(",") if name.strip()]
    if variant not in {"base", "tta-v1"}:
        raise typer.BadParameter("variant must be base or tta-v1", param_hint="--variant")
    allowed = {"debug", "train", "validation", "test"}
    if not names or len(names) != len(set(names)) or any(name not in allowed for name in names):
        raise typer.BadParameter(
            "splits must be unique names from debug,train,validation,test",
            param_hint="--splits",
        )
    try:
        project_config = ProjectConfig.load(config)
        upstream_sha = upstream_sha_file.read_text(encoding="utf-8").strip()
        if not upstream_sha:
            raise ValueError("pinned upstream SHA file is empty")
        split_indexes = {
            name: Path(f"data/indexes/{name}-sampled.jsonl") for name in names
        }
        if variant == "tta-v1":
            result = summarize_tta_cache(
                split_indexes,
                cache_root,
                upstream_sha,
                project_config.model.repo_id,
                project_config.model.dtype,
                output,
            )
        else:
            result = summarize_base_cache(
                split_indexes,
                cache_root,
                upstream_sha,
                project_config.model.repo_id,
                project_config.model.base_resolution_level,
                project_config.model.dtype,
                output,
            )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        typer.echo(f"cache-summary preflight failed: {exc}")
        raise typer.Exit(code=1) from exc
    global_summary = result.payload["global"]
    assert isinstance(global_summary, dict)
    typer.echo(
        f"total={global_summary['total']} complete={global_summary['complete']} "
        f"missing={global_summary['missing']} invalid={global_summary['invalid']} "
        f"success_rate={float(global_summary['success_rate']):.3f} output={output}"
    )
    if result.exit_code:
        raise typer.Exit(code=result.exit_code)


@app.command("build-table")
def build_table(
    split: str = typer.Option(..., help="Frozen train, validation, or test split."),
    features: str = typer.Option(..., help="Frozen feature set: raw or all."),
    output: Path = TABLE_OUTPUT_OPTION,
    direction: Path | None = DIRECTION_OPTION,
    index: Path | None = SAMPLED_INDEX_OPTION,
    cache_root: Path = CACHE_ROOT_OPTION,
    upstream_sha_file: Path = UPSTREAM_SHA_OPTION,
    config: Path = INFER_CONFIG_OPTION,
) -> None:
    """Build a deterministic capped raw or six-feature table from exact cache."""
    if features not in {"raw", "all"}:
        raise typer.BadParameter("features must be raw or all", param_hint="--features")
    if split not in {"train", "validation", "test"}:
        raise typer.BadParameter(
            "split must be train, validation, or test", param_hint="--split"
        )
    if (split == "validation" or features == "all") and direction is None:
        raise typer.BadParameter(
            "this table requires a frozen train direction artifact", param_hint="--direction"
        )
    direction_path = direction or Path("artifacts/models/raw-direction.json")
    try:
        project_config = ProjectConfig.load(config)
        upstream_sha = upstream_sha_file.read_text(encoding="utf-8").strip()
        if not upstream_sha:
            raise ValueError("pinned upstream SHA file is empty")
        if features == "all":
            result = build_feature_table_from_cache(
                index or Path(f"data/indexes/{split}-sampled.jsonl"),
                cache_root,
                upstream_sha,
                project_config.model.repo_id,
                project_config.model.dtype,
                output,
                direction_path,
                split=split,
                min_depth_m=project_config.data.min_depth_m,
                max_depth_m=project_config.data.max_depth_m,
                log_error_threshold=project_config.label.log_error_threshold,
                max_pixels=project_config.data.max_pixels_per_frame,
                seed=project_config.seed,
            )
        else:
            result = build_raw_table_from_cache(
                index or Path(f"data/indexes/{split}-sampled.jsonl"),
                cache_root,
                upstream_sha,
                project_config.model.repo_id,
                project_config.model.base_resolution_level,
                project_config.model.dtype,
                output,
                direction_path,
                split=split,
                min_depth_m=project_config.data.min_depth_m,
                max_depth_m=project_config.data.max_depth_m,
                log_error_threshold=project_config.label.log_error_threshold,
                max_pixels=project_config.data.max_pixels_per_frame,
                seed=project_config.seed,
            )
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
        typer.echo(f"build-table preflight failed: {exc}")
        raise typer.Exit(code=1) from exc
    if features == "all":
        typer.echo(
            f"split={split} frames={result.frames} rows={result.rows} "
            f"sequences={result.sequences} direction_multiplier={result.direction_multiplier} "
            f"output={output}"
        )
    else:
        typer.echo(
            f"split={split} frames={result.frames} rows={result.rows} "
            f"direction_multiplier={result.direction_multiplier} "
            f"spearman_rho={result.spearman_rho:.6f} output={output}"
        )


@app.command("table-check")
def table_check(table: Path = TABLE_CHECK_ARGUMENT) -> None:
    """Validate the frozen Day 18 feature-table health contract."""
    try:
        summary = check_feature_table(table)
    except (OSError, ValueError, TypeError) as exc:
        typer.echo(f"table-check failed: {exc}")
        raise typer.Exit(code=1) from exc
    typer.echo(
        f"rows={summary['rows']} sequences={summary['sequences']} "
        f"positive_labels={summary['positive_labels']} "
        f"negative_labels={summary['negative_labels']} "
        f"minimum_rows_per_sequence={summary['minimum_rows_per_sequence']}"
    )


@app.command("table-schema")
def table_schema(table: Path = TABLE_SCHEMA_ARGUMENT) -> None:
    """Print the ordered feature-table schema for a reproducibility snapshot."""
    try:
        frame = pd.read_parquet(table)
    except (OSError, ValueError, TypeError) as exc:
        typer.echo(f"table-schema failed: {exc}")
        raise typer.Exit(code=1) from exc
    for name, dtype in frame.dtypes.items():
        typer.echo(f"{name} {dtype}")


@app.command("audit-tta")
def audit_tta(
    split: str = typer.Option(..., help="Frozen split name; Day 15-17 requires debug."),
    output: Path = TTA_AUDIT_OUTPUT_OPTION,
    figures_root: Path = TTA_AUDIT_FIGURES_OPTION,
    direction: Path = TTA_AUDIT_DIRECTION_OPTION,
    limit: int = TTA_AUDIT_LIMIT_OPTION,
    index: Path | None = SAMPLED_INDEX_OPTION,
    cache_root: Path = CACHE_ROOT_OPTION,
    upstream_sha_file: Path = UPSTREAM_SHA_OPTION,
    config: Path = INFER_CONFIG_OPTION,
) -> None:
    """Generate fixed-scale flip, TTA-scale, and six-feature debug audits."""
    try:
        project_config = ProjectConfig.load(config)
        upstream_sha = upstream_sha_file.read_text(encoding="utf-8").strip()
        if not upstream_sha:
            raise ValueError("pinned upstream SHA file is empty")
        result = audit_tta_index(
            index or Path(f"data/indexes/{split}-sampled.jsonl"),
            cache_root,
            upstream_sha,
            project_config.model.repo_id,
            project_config.model.dtype,
            direction,
            output,
            figures_root,
            split=split,
            min_depth_m=project_config.data.min_depth_m,
            max_depth_m=project_config.data.max_depth_m,
            limit=limit,
        )
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
        typer.echo(f"audit-tta preflight failed: {exc}")
        raise typer.Exit(code=1) from exc
    typer.echo(
        f"split={result['split']} frames={result['frames']} "
        f"test_split_used={result['test_split_used']} output={output} "
        f"figures_root={figures_root}"
    )


@app.command("fit-logistic")
def fit_logistic(
    train_table: Path = TRAIN_TABLE_OPTION,
    output: Path = MODEL_OUTPUT_OPTION,
    metrics_output: Path = FIT_METRICS_OUTPUT_OPTION,
    config: Path = INFER_CONFIG_OPTION,
    upstream_sha_file: Path = UPSTREAM_SHA_OPTION,
) -> None:
    """Fit the preregistered proposed logistic model on train data only."""
    try:
        result = fit_logistic_table(
            train_table,
            output,
            metrics_output,
            config_path=config,
            upstream_sha_file=upstream_sha_file,
        )
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
        typer.echo(f"fit-logistic failed: {exc}")
        raise typer.Exit(code=1) from exc
    typer.echo(
        f"split=train rows={result['rows']} converged={result['converged']} "
        f"iterations={result['iterations']} output={output} metrics={metrics_output}"
    )


@app.command("fit-isotonic")
def fit_isotonic(
    train_table: Path = TRAIN_TABLE_OPTION,
    output: Path = MODEL_OUTPUT_OPTION,
) -> None:
    """Fit train-only isotonic and empirical-CDF baseline states."""
    try:
        result = fit_isotonic_table(train_table, output)
    except (OSError, ValueError, TypeError) as exc:
        typer.echo(f"fit-isotonic failed: {exc}")
        raise typer.Exit(code=1) from exc
    typer.echo(
        f"split=train rows={result['rows']} training_sha256={result['training_sha256']} "
        f"output={output} raw_cdf={result['outputs']['raw-confidence']} "
        f"tta_cdf={result['outputs']['tta-only']}"
    )


@app.command("evaluate")
def evaluate(
    split: str = typer.Option(..., help="Evaluation split: validation or test."),
    table: Path = EVALUATION_TABLE_OPTION,
    models_dir: Path = MODELS_DIR_OPTION,
    output: Path = EVALUATION_OUTPUT_OPTION,
    frozen: Path = FROZEN_METHOD_OPTION,
    proposed_model: Path | None = PROPOSED_MODEL_OPTION,
    figures_root: Path = EVALUATION_FIGURES_OPTION,
    model_manifest: Path = MODEL_MANIFEST_OPTION,
    source_manifest: Path = SOURCE_MANIFEST_OPTION,
) -> None:
    """Evaluate calibrated risk methods with validation/test freeze guards."""
    if split == "test" and not frozen.is_file():
        typer.echo("evaluate failed: frozen-method.json is required before test evaluation")
        raise typer.Exit(code=1)
    if split == "test" and not model_manifest.is_file():
        typer.echo("evaluate failed: pre-test model manifest is required before test evaluation")
        raise typer.Exit(code=1)
    if split == "test" and not source_manifest.is_file():
        typer.echo("evaluate failed: pre-test source manifest is required before test evaluation")
        raise typer.Exit(code=1)
    try:
        if split == "test":
            with frozen_evaluation_lock(
                model_manifest, source_manifest, root=Path.cwd()
            ):
                summary, per_sequence = evaluate_table_path(
                    table,
                    models_dir,
                    output,
                    split=split,
                    frozen_path=frozen,
                    figures_root=figures_root,
                )
        else:
            summary, per_sequence = evaluate_table_path(
                table,
                models_dir,
                output,
                split=split,
                proposed_model_path=proposed_model,
                figures_root=figures_root,
            )
    except (OSError, ValueError, TypeError) as exc:
        typer.echo(f"evaluate failed: {exc}")
        raise typer.Exit(code=1) from exc
    typer.echo(
        f"split={split} methods={summary['method'].nunique()} "
        f"sequences={per_sequence['sequence'].nunique()} output={output}"
    )


@app.command("fit-sensitivity")
def fit_sensitivity(
    train_table: Path = TRAIN_TABLE_OPTION,
    raw_train_table: Path = RAW_TRAIN_TABLE_OPTION,
    output_dir: Path = ABLATION_MODELS_OPTION,
    registry: Path = SENSITIVITY_REGISTRY_OPTION,
    config: Path = INFER_CONFIG_OPTION,
    upstream_sha_file: Path = UPSTREAM_SHA_OPTION,
) -> None:
    """Fit the two preregistered train-only label sensitivity models."""
    try:
        result = fit_sensitivity_models(
            train_table,
            raw_train_table,
            output_dir,
            registry,
            feature_names=FEATURE_NAMES[:3],
            config_path=config,
            upstream_sha_file=upstream_sha_file,
            created_at="2026-08-01T00:00:00+00:00",
        )
    except (OSError, ValueError, TypeError) as exc:
        typer.echo(f"fit-sensitivity failed: {exc}")
        raise typer.Exit(code=1) from exc
    typer.echo(
        f"split=train models={len(result['models'])} test_split_used=False "
        f"registry={registry}"
    )


@app.command("evaluate-ablations")
def evaluate_ablation_models(
    train_table: Path = TRAIN_TABLE_OPTION,
    validation_table: Path = VALIDATION_TABLE_OPTION,
    output: Path = ABLATION_OUTPUT_OPTION,
    models_dir: Path = ABLATION_MODELS_OPTION,
    config: Path = INFER_CONFIG_OPTION,
    upstream_sha_file: Path = UPSTREAM_SHA_OPTION,
) -> None:
    """Refit six cumulative feature ablations on train and evaluate validation."""
    try:
        training_sha = sha256_file(train_table)
        config_sha = sha256_file(config)
        upstream_sha = upstream_sha_file.read_text(encoding="utf-8").strip()
        if not upstream_sha:
            raise ValueError("pinned upstream SHA file is empty")
        result = evaluate_ablations(
            train_table,
            validation_table,
            output,
            models_dir,
            training_sha256=training_sha,
            config_sha256=config_sha,
            upstream_sha=upstream_sha,
            created_at="2026-08-01T00:00:00+00:00",
        )
    except (OSError, ValueError, TypeError) as exc:
        typer.echo(f"evaluate-ablations failed: {exc}")
        raise typer.Exit(code=1) from exc
    typer.echo(
        f"split=validation ablations={result['method'].nunique()} "
        f"rows={len(result)} output={output} models_dir={models_dir}"
    )


@app.command("report-milestone")
def report_milestone(
    milestone: str = typer.Option(..., help="Milestone identifier; only M2 is available."),
    output: Path = MILESTONE_OUTPUT_OPTION,
) -> None:
    """Generate the preregistered M2 evidence and branch decision."""
    if milestone != "M2":
        raise typer.BadParameter("only milestone M2 is implemented", param_hint="--milestone")
    try:
        result = generate_m2_report(
            Path("artifacts/cache/train-raw.parquet"),
            Path("artifacts/cache/validation-raw.parquet"),
            Path("artifacts/metrics/validation-raw-confidence-audit.json"),
            output,
            Path("artifacts/metrics/m2-problem-validation.json"),
            Path("artifacts/figures/day14/validation-pseudo-reliability.png"),
        )
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
        typer.echo(f"report-milestone preflight failed: {exc}")
        raise typer.Exit(code=1) from exc
    typer.echo(
        f"milestone=M2 decision={result['decision']} "
        f"test_split_used={result['test_split_used']} output={output}"
    )


@app.command("report")
def report(
    metrics_2d: Path = REPORT_METRICS_2D_OPTION,
    metrics_3d: Path = REPORT_METRICS_3D_OPTION,
    sensitivity: Path = REPORT_SENSITIVITY_OPTION,
    runtime: Path = REPORT_RUNTIME_OPTION,
    failure_cases: Path = REPORT_FAILURE_CASES_OPTION,
    output: Path = REPORT_OUTPUT_OPTION,
) -> None:
    """Generate the engineering report only from a complete main metric set."""
    required = {
        "2D metrics": metrics_2d,
        "3D metrics": metrics_3d,
        "sensitivity": sensitivity,
        "runtime": runtime,
        "failure cases": failure_cases,
    }
    try:
        write_engineering_report(required, output)
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        typer.echo(f"report preflight failed: {exc}")
        raise typer.Exit(code=1) from exc
    typer.echo(f"Wrote engineering report to {output}")


@app.command("publish-results")
def publish_results(
    root: Path = PUBLICATION_ROOT_OPTION,
    output: Path = PUBLICATION_OUTPUT_OPTION,
    report_output: Path = PUBLICATION_REPORT_OPTION,
) -> None:
    """Publish canonical Markdown strictly from frozen result artifacts."""
    try:
        write_final_results(root, output)
        write_technical_report(root, report_output)
    except (OSError, ValueError, TypeError, pd.errors.ParserError) as exc:
        typer.echo(f"publish-results preflight failed: {exc}")
        raise typer.Exit(code=1) from exc
    typer.echo(f"Published final results to {output} and report to {report_output}")


@app.command("verify-artifacts")
def verify_artifacts(
    manifest: Path = ARTIFACT_MANIFEST_OPTION,
    root: Path = ARTIFACT_ROOT_OPTION,
) -> None:
    """Verify an existing release manifest against exact files and hashes."""
    try:
        payload = verify_artifact_manifest(manifest, root=root)
    except (OSError, ValueError, TypeError) as exc:
        typer.echo(f"verify-artifacts failed: {exc}")
        raise typer.Exit(code=1) from exc
    typer.echo(f"verified={len(payload['artifacts'])} manifest={manifest}")


@app.command("benchmark-runtime")
def benchmark_runtime_command(
    variant: str = BENCHMARK_VARIANT_OPTION,
    resolution_level: int = BENCHMARK_LEVEL_OPTION,
    output: Path = BENCHMARK_OUTPUT_OPTION,
    index: Path = BENCHMARK_INDEX_OPTION,
    config: Path = INFER_CONFIG_OPTION,
    frozen: Path = BENCHMARK_FROZEN_OPTION,
    models_dir: Path = BENCHMARK_MODELS_OPTION,
    direction: Path = BENCHMARK_DIRECTION_OPTION,
) -> None:
    """Run one uncached 5-warm-up/50-frame benchmark in this fresh process."""
    try:
        project_config = ProjectConfig.load(config)
        rows = [json.loads(line) for line in index.read_text(encoding="utf-8").splitlines()]
        scorer = None
        raw_direction = 1
        if variant == "tta-v1":
            scorer = load_frozen_scorer_registry(
                models_dir, frozen, root=Path.cwd()
            )["proposed-logistic"]
            direction_payload = json.loads(direction.read_text(encoding="utf-8"))
            raw_direction = direction_payload["direction_multiplier"]
        table = benchmark_runtime(
            rows,
            adapter_factory=lambda: UniDepthAdapter(
                repo_id=project_config.model.repo_id,
                device=project_config.device,
                dtype=project_config.model.dtype,
            ),
            rgb_loader=lambda path: np.asarray(
                Image.open(path).convert("RGB"), dtype=np.uint8
            ),
            variant=variant,
            resolution_level=resolution_level,
            proposed_scorer=scorer,
            raw_direction=raw_direction,
        )
        save_runtime_table(table, output)
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
        typer.echo(f"benchmark-runtime failed: {exc}")
        raise typer.Exit(code=1) from exc
    typer.echo(
        f"variant={variant} measured_frames=50 rows={len(table)} "
        f"cache_hits=0 output={output}"
    )


@app.command("combine-runtime")
def combine_runtime(
    inputs: list[Path] = RUNTIME_INPUTS_ARGUMENT,
    output: Path = RUNTIME_OUTPUT_OPTION,
) -> None:
    """Combine fresh-process shards after enforcing identical fixed frames."""
    try:
        tables = [
            pd.read_csv(
                path,
                dtype={
                    "sequence": "string",
                    "frame": "string",
                    "variant": "string",
                    "status": "string",
                },
            )
            for path in inputs
        ]
        if any(tuple(table.columns) != RUNTIME_COLUMNS for table in tables):
            raise ValueError("runtime shard schema mismatch")
        combined = pd.concat(tables, ignore_index=True)
        summary = summarize_runtime(combined)
        save_runtime_table(combined, output)
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        typer.echo(f"combine-runtime failed: {exc}")
        raise typer.Exit(code=1) from exc
    for row in summary.itertuples(index=False):
        typer.echo(
            f"variant={row.variant} frames={row.frames} mean_ms={row.mean_latency_ms:.3f} "
            f"p50_ms={row.p50_latency_ms:.3f} p95_ms={row.p95_latency_ms:.3f} "
            f"peak_vram_mb={row.max_peak_vram_mb:.3f} serial_fps={row.serial_fps:.3f}"
        )
    typer.echo(f"output={output} rows={len(combined)}")


@app.command("audit-labels")
def audit_labels(
    split: str = typer.Option(..., help="Frozen split name."),
    output: Path = LABEL_OUTPUT_OPTION,
    index: Path | None = SAMPLED_INDEX_OPTION,
    cache_root: Path = CACHE_ROOT_OPTION,
    figures_root: Path = LABEL_FIGURES_ROOT_OPTION,
    upstream_sha_file: Path = UPSTREAM_SHA_OPTION,
    config: Path = INFER_CONFIG_OPTION,
) -> None:
    """Audit frozen base-cache bad-depth labels without model inference."""
    project_config = ProjectConfig.load(config)
    try:
        upstream_sha = upstream_sha_file.read_text(encoding="utf-8").strip()
        if not upstream_sha:
            raise ValueError("pinned upstream SHA file is empty")
        result = audit_labels_index(
            index or Path(f"data/indexes/{split}-sampled.jsonl"),
            cache_root,
            upstream_sha,
            project_config.model.repo_id,
            project_config.model.base_resolution_level,
            project_config.model.dtype,
            output,
            figures_root,
            split,
            project_config.data.min_depth_m,
            project_config.data.max_depth_m,
            project_config.label.log_error_threshold,
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        typer.echo(f"audit-labels preflight failed: {exc}")
        raise typer.Exit(code=1) from exc
    payload = json.loads(output.read_text(encoding="utf-8"))
    global_counts = payload["global"]
    fraction = global_counts["bad_fraction"]
    fraction_text = f"{fraction:.3f}" if fraction is not None else "n/a"
    typer.echo(
        f"total={result.total} succeeded={result.succeeded} failed={result.failed} "
        f"valid_pixels={global_counts['valid_pixels']} bad_pixels={global_counts['bad_pixels']} "
        f"bad_fraction={fraction_text} threshold={project_config.label.log_error_threshold} output={output}"
    )
    if fraction is not None and not 0.01 <= fraction <= 0.80:
        typer.echo("WARNING: bad fraction outside [0.01, 0.80]")
    if result.exit_code:
        raise typer.Exit(code=result.exit_code)


@app.command("audit-detection")
def audit_detection(
    split: str = typer.Option(..., help="Frozen split name."),
    output: Path = DETECTION_OUTPUT_OPTION,
    figure: Path = DETECTION_FIGURE_OPTION,
    index: Path | None = SAMPLED_INDEX_OPTION,
    cache_root: Path = CACHE_ROOT_OPTION,
    upstream_sha_file: Path = UPSTREAM_SHA_OPTION,
    config: Path = INFER_CONFIG_OPTION,
) -> None:
    """Audit unoriented raw confidence and image percentiles without model inference."""
    try:
        _validate_detection_artifact_paths(output, figure)
    except ValueError as exc:
        typer.echo(f"audit-detection preflight failed: {exc}")
        raise typer.Exit(code=1) from exc
    project_config = ProjectConfig.load(config)
    try:
        upstream_sha = upstream_sha_file.read_text(encoding="utf-8").strip()
        if not upstream_sha:
            raise ValueError("pinned upstream SHA file is empty")
        result = audit_detection_index(
            index or Path(f"data/indexes/{split}-sampled.jsonl"),
            cache_root,
            upstream_sha,
            project_config.model.repo_id,
            project_config.model.base_resolution_level,
            project_config.model.dtype,
            output,
            figure,
            split,
            project_config.data.min_depth_m,
            project_config.data.max_depth_m,
            project_config.label.log_error_threshold,
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        typer.echo(f"audit-detection preflight failed: {exc}")
        raise typer.Exit(code=1) from exc
    payload = json.loads(output.read_text(encoding="utf-8"))

    def mean_metric(method: str, metric: str) -> str:
        values = [float(frame[method][metric]) for frame in payload["per_frame"]]
        return f"{np.mean(values):.3f}" if values else "n/a"

    typer.echo(
        f"total={result.total} succeeded={result.succeeded} failed={result.failed} "
        f"raw_mean_auroc={mean_metric('raw', 'auroc')} "
        f"raw_mean_auprc={mean_metric('raw', 'auprc')} "
        f"percentile_mean_auroc={mean_metric('percentile', 'auroc')} "
        f"percentile_mean_auprc={mean_metric('percentile', 'auprc')} "
        f"output={output} figure={figure}"
    )
    if result.exit_code:
        raise typer.Exit(code=result.exit_code)


@app.command("audit-confidence")
def audit_confidence(
    split: str = typer.Option(..., help="Frozen split name."),
    output: Path = CONFIDENCE_OUTPUT_OPTION,
    figure: Path = CONFIDENCE_FIGURE_OPTION,
    table: Path | None = RAW_TABLE_OPTION,
    metrics_output: Path | None = METRICS_OUTPUT_OPTION,
    index: Path | None = SAMPLED_INDEX_OPTION,
    cache_root: Path = CACHE_ROOT_OPTION,
    upstream_sha_file: Path = UPSTREAM_SHA_OPTION,
    config: Path = INFER_CONFIG_OPTION,
) -> None:
    """Audit debug-only raw-confidence sparsification from frozen base cache, without fitting."""
    if table is not None:
        try:
            metrics = audit_raw_table(
                table,
                output,
                metrics_output or Path(f"artifacts/metrics/{split}-raw-confidence-audit.json"),
                Path(f"artifacts/figures/day13/{split}"),
                split=split,
            )
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
            typer.echo(f"audit-confidence table preflight failed: {exc}")
            raise typer.Exit(code=1) from exc
        methods = metrics["global"]
        assert isinstance(methods, dict)
        raw = methods["raw_risk"]
        assert isinstance(raw, dict)
        typer.echo(
            f"split={split} rows={metrics['rows']} frames={metrics['frames']} "
            f"raw_auroc={float(raw['auroc']):.6f} raw_ause={float(raw['ause']):.6f} "
            f"output={output}"
        )
        return
    try:
        validate_confidence_artifact_paths(output, figure)
    except ValueError as exc:
        typer.echo(f"audit-confidence preflight failed: {exc}")
        raise typer.Exit(code=1) from exc
    project_config = ProjectConfig.load(config)
    try:
        upstream_sha = upstream_sha_file.read_text(encoding="utf-8").strip()
        if not upstream_sha:
            raise ValueError("pinned upstream SHA file is empty")
        result = audit_confidence_index(
            index or Path(f"data/indexes/{split}-sampled.jsonl"), cache_root, upstream_sha,
            project_config.model.repo_id, project_config.model.base_resolution_level,
            project_config.model.dtype, output, figure, split, project_config.data.min_depth_m,
            project_config.data.max_depth_m, project_config.label.log_error_threshold,
            project_config.seed, project_config.data.max_pixels_per_frame,
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        typer.echo(f"audit-confidence preflight failed: {exc}")
        raise typer.Exit(code=1) from exc
    payload = json.loads(output.read_text(encoding="utf-8"))
    methods = payload["methods"]
    typer.echo(
        f"total={result.total} succeeded={result.succeeded} failed={result.failed} "
        f"sampled_pixels={payload['sampled_pixels']} raw_aurc={methods.get('raw', {}).get('aurc', 'n/a')} "
        f"output={output} figure={figure}"
    )
    if result.exit_code:
        raise typer.Exit(code=result.exit_code)


@app.command("data-check")
def data_check(
    split: str = typer.Option(..., help="One or more comma-separated frozen split names."),
    raw_root: Path = RAW_TUM_ROOT_OPTION,
) -> None:
    """Validate required TUM files and directories without downloading data."""
    requested_splits = {name.strip() for name in split.split(",") if name.strip()}
    entries = load_manifest(Path("configs/splits/tum_rgbd.yaml"))
    available_splits = {entry.split for entry in entries}
    unknown_splits = requested_splits - available_splits
    if not requested_splits or unknown_splits:
        typer.echo(f"Unknown split(s): {', '.join(sorted(unknown_splits))}")
        raise typer.Exit(code=1)

    has_missing = False
    for entry in entries:
        if entry.split not in requested_splits:
            continue
        missing = validate_sequence(raw_root / entry.expected_root)
        if missing:
            has_missing = True
            typer.echo(f"{entry.name}: missing {', '.join(missing)}")
        else:
            typer.echo(f"{entry.name}: OK")
    if has_missing:
        raise typer.Exit(code=1)


@app.command("reconstruct")
def reconstruct(
    sequence: str | None = RECONSTRUCTION_SEQUENCE_OPTION,
    method: str | None = RECONSTRUCTION_METHOD_OPTION,
    coverage: float | None = RECONSTRUCTION_COVERAGE_OPTION,
    output: Path | None = RECONSTRUCTION_OUTPUT_OPTION,
    split: str | None = RECONSTRUCTION_SPLIT_OPTION,
    methods: str | None = RECONSTRUCTION_METHODS_OPTION,
    coverages: str | None = RECONSTRUCTION_COVERAGES_OPTION,
    output_dir: Path | None = RECONSTRUCTION_OUTPUT_DIR_OPTION,
    index: Path = RECONSTRUCTION_INDEX_OPTION,
    cache_root: Path = CACHE_ROOT_OPTION,
    upstream_sha_file: Path = UPSTREAM_SHA_OPTION,
    config: Path = INFER_CONFIG_OPTION,
    models_dir: Path = RECONSTRUCTION_MODELS_DIR_OPTION,
    frozen: Path = FROZEN_METHOD_OPTION,
    direction: Path = RECONSTRUCTION_DIRECTION_OPTION,
) -> None:
    """Fuse one sampled TUM sequence into a world-coordinate RGB point cloud."""
    try:
        project_config = ProjectConfig.load(config)
        upstream_sha = upstream_sha_file.read_text(encoding="utf-8").strip()
        if not upstream_sha:
            raise ValueError("pinned upstream SHA file is empty")
        single_mode = any(value is not None for value in (sequence, method, coverage, output))
        batch_mode = any(
            value is not None for value in (split, methods, coverages, output_dir)
        )
        if single_mode == batch_mode:
            raise ValueError("choose exactly one complete single or batch reconstruction mode")
        if batch_mode:
            if any(value is None for value in (split, methods, coverages, output_dir)):
                raise ValueError("batch mode requires split, methods, coverages and output-dir")
            assert split is not None and methods is not None
            assert coverages is not None and output_dir is not None
            method_names = tuple(name.strip() for name in methods.split(",") if name.strip())
            coverage_values = tuple(
                float(value.strip()) for value in coverages.split(",") if value.strip()
            )
            direction_payload = json.loads(direction.read_text(encoding="utf-8"))
            raw_direction = int(direction_payload["direction_multiplier"])
            manifest = reconstruct_split_from_index(
                index,
                split=split,
                methods=method_names,
                coverages=coverage_values,
                output_dir=output_dir,
                cache_root=cache_root,
                upstream_sha=upstream_sha,
                repo_id=project_config.model.repo_id,
                resolution_level=project_config.model.base_resolution_level,
                dtype=project_config.model.dtype,
                min_depth_m=project_config.data.min_depth_m,
                max_depth_m=project_config.data.max_depth_m,
                voxel_size_m=project_config.evaluation.voxel_size_m,
                raw_direction=raw_direction,
                models_dir=models_dir,
                frozen_path=frozen,
                root=Path.cwd(),
                progress=typer.echo,
            )
            reused = sum(bool(record["reused"]) for record in manifest["records"])
            typer.echo(
                f"jobs={manifest['jobs']} reused={reused} "
                f"manifest={output_dir / 'manifest.json'}"
            )
            return
        if any(value is None for value in (sequence, method, coverage, output)):
            raise ValueError("single mode requires sequence, method, coverage and output")
        assert sequence is not None and method is not None
        assert coverage is not None and output is not None
        summary = reconstruct_sequence_from_index(
            index,
            sequence=sequence,
            method=method,
            coverage=coverage,
            output_path=output,
            cache_root=cache_root,
            upstream_sha=upstream_sha,
            repo_id=project_config.model.repo_id,
            resolution_level=project_config.model.base_resolution_level,
            dtype=project_config.model.dtype,
            min_depth_m=project_config.data.min_depth_m,
            max_depth_m=project_config.data.max_depth_m,
            voxel_size_m=project_config.evaluation.voxel_size_m,
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        typer.echo(f"reconstruct preflight failed: {exc}")
        raise typer.Exit(code=1) from exc
    span = summary.bounds_max - summary.bounds_min
    typer.echo(
        f"frames={summary.frames} input_points={summary.input_points} "
        f"fused_points={summary.fused_points} "
        f"bbox_min={','.join(f'{value:.6f}' for value in summary.bounds_min)} "
        f"bbox_max={','.join(f'{value:.6f}' for value in summary.bounds_max)} "
        f"bbox_span={','.join(f'{value:.6f}' for value in span)} output={output}"
    )


@app.command("evaluate-3d")
def evaluate_3d(
    split: str = POINTCLOUD_SPLIT_OPTION,
    pointcloud_dir: Path = POINTCLOUD_DIR_OPTION,
    threshold_m: float = POINTCLOUD_THRESHOLD_OPTION,
    output: Path = POINTCLOUD_METRICS_OUTPUT_OPTION,
    figures_root: Path = POINTCLOUD_FIGURES_OPTION,
) -> None:
    """Compute per-sequence and macro bidirectional point-cloud metrics."""
    try:
        table = evaluate_pointcloud_directory(
            pointcloud_dir,
            split=split,
            threshold_m=threshold_m,
            output_path=output,
            figures_root=figures_root,
            root=Path.cwd(),
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        typer.echo(f"evaluate-3d preflight failed: {exc}")
        raise typer.Exit(code=1) from exc
    sequence_rows = int((table["aggregation"] == "sequence").sum())
    macro_rows = int((table["aggregation"] == "macro_mean").sum())
    typer.echo(
        f"rows={len(table)} sequence_rows={sequence_rows} macro_rows={macro_rows} "
        f"output={output} figures={figures_root}"
    )


@app.command("data-index")
def data_index(
    sequence_root: Path = SEQUENCE_ROOT_OPTION,
    output: Path = INDEX_OUTPUT_OPTION,
) -> None:
    """Build a deterministic, auditable TUM RGB-D frame index."""
    sequence = TUMSequence(sequence_root)
    frames = sequence.frames()
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for frame, provenance in zip(frames, sequence.match_provenance, strict=True):
        rows.append(
            {
                "depth_path": frame.depth_path.as_posix(),
                "depth_timestamp_s": provenance["depth_timestamp_s"],
                "pose_timestamp_s": provenance["pose_timestamp_s"],
                "rgb_depth_delta_s": provenance["rgb_depth_delta_s"],
                "rgb_depth_max_delta_s": sequence.rgb_depth_max_delta_s,
                "rgb_path": frame.rgb_path.as_posix(),
                "rgb_pose_delta_s": provenance["rgb_pose_delta_s"],
                "rgb_pose_max_delta_s": sequence.rgb_pose_max_delta_s,
                "rgb_timestamp_s": provenance["rgb_timestamp_s"],
                "sequence": frame.sequence,
            }
        )
    output.write_text(
        "".join(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n" for row in rows),
        encoding="utf-8",
    )
    typer.echo(
        " ".join(
            [
                f"frames={len(frames)}",
                f"rgb_depth_matches={len(frames) + sequence.unmatched_counts['rgb_pose']}",
                f"unmatched_rgb_depth={sequence.unmatched_counts['rgb_depth']}",
                f"unmatched_rgb_pose={sequence.unmatched_counts['rgb_pose']}",
            ]
        )
    )


@app.command("sample-frames")
def sample_frames(
    split: str = typer.Option(..., help="Exactly one frozen split name."),
    output: Path = INDEX_OUTPUT_OPTION,
    config: Path = SAMPLE_CONFIG_OPTION,
    manifest: Path = SAMPLE_MANIFEST_OPTION,
) -> None:
    """Write a deterministic time-sampled TUM frame index for one frozen split."""
    project_config = ProjectConfig.load(config)
    entries = load_manifest(manifest)
    split_entries = [entry for entry in entries if entry.split == split]
    if split not in {entry.split for entry in entries}:
        typer.echo(f"Unknown split: {split}")
        raise typer.Exit(code=1)

    raw_root = Path(project_config.data.root)
    sequences = []
    for entry in split_entries:
        sequence_root = raw_root / entry.expected_root
        missing = validate_sequence(sequence_root)
        if missing:
            typer.echo(f"{entry.name}: missing {', '.join(missing)}")
            raise typer.Exit(code=1)
        sequence = TUMSequence(
            sequence_root,
            rgb_depth_max_delta_s=project_config.data.max_rgb_depth_delta_s,
            rgb_pose_max_delta_s=project_config.data.max_rgb_pose_delta_s,
        )
        frames = sequence.frames()
        sequences.append((entry, frames, sample_by_time(frames, project_config.data.frame_interval_s)))

    rows: list[dict[str, object]] = []
    for entry, _, sampled_frames in sequences:
        for frame in sampled_frames:
            rows.append(
                {
                    "depth_path": frame.depth_path.as_posix(),
                    "intrinsics": frame.intrinsics.tolist(),
                    "pose_t_xyz_q_xyzw": frame.pose_t_xyz_q_xyzw.tolist(),
                    "rgb_path": frame.rgb_path.as_posix(),
                    "sequence": frame.sequence,
                    "split": entry.split,
                    "timestamp_s": frame.timestamp_s,
                }
            )

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "".join(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n" for row in rows),
        encoding="utf-8",
    )
    for entry, frames, sampled_frames in sequences:
        typer.echo(f"{entry.name}: matched={len(frames)} sampled={len(sampled_frames)}")
    typer.echo(f"total_rows={len(rows)}")
