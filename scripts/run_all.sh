#!/usr/bin/env bash
set -euo pipefail

ROOT="$(git rev-parse --show-toplevel)"
cd "$ROOT"

PYTHON="${TD3D_PYTHON:-$ROOT/.venv/bin/python}"
TD3D_BIN="${TD3D_CLI:-$ROOT/.venv/bin/td3d}"
CONFIG="$ROOT/configs/base.yaml"
UPSTREAM_SHA="$ROOT/artifacts/env/unidepth-commit.txt"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$ROOT/artifacts/cache/matplotlib}"
mkdir -p "$MPLCONFIGDIR"

if [[ ! -x "$PYTHON" || ! -x "$TD3D_BIN" ]]; then
  echo "Missing executable Python/td3d environment under $ROOT/.venv" >&2
  exit 2
fi

td3d() {
  env -u PYTHONPATH "$TD3D_BIN" "$@"
}

# A stage-manifest is the only accepted skip signal; output existence is insufficient.
stage_check() {
  env -u PYTHONPATH "$PYTHON" -m trustdepth3d.pipelines.stage_manifest check "$@"
}

stage_record() {
  env -u PYTHONPATH "$PYTHON" -m trustdepth3d.pipelines.stage_manifest record "$@"
}

run_debug() {
  local work="$ROOT/artifacts/cache/reproduce-debug"
  local manifests="$work/manifests"
  local sampled="$work/indexes/debug-sampled.jsonl"
  local train_index="$work/indexes/debug-as-train.jsonl"
  local validation_index="$work/indexes/debug-as-validation.jsonl"
  local one_frame_index="$work/indexes/debug-one-frame.jsonl"
  local started elapsed commit gpu_info
  local stage_total=7
  local stage_reused=0
  started="$(date +%s)"
  mkdir -p "$manifests"

  if stage_check --manifest "$manifests/index.done.json" \
      --input "$CONFIG" --input "$ROOT/configs/splits/tum_rgbd.yaml" \
      --input "$ROOT/src/trustdepth3d/pipelines/reproduce.py" \
      --output "$work/indexes"; then
    stage_reused=$((stage_reused + 1))
  else
    td3d data-check --split debug --raw-root "$ROOT/data/raw/tum"
    td3d sample-frames --split debug --output "$sampled" --config "$CONFIG"
    env -u PYTHONPATH "$PYTHON" -m trustdepth3d.pipelines.reproduce \
      --source "$sampled" --output-dir "$work/indexes"
    stage_record --manifest "$manifests/index.done.json" \
      --input "$CONFIG" --input "$ROOT/configs/splits/tum_rgbd.yaml" \
      --input "$ROOT/src/trustdepth3d/pipelines/reproduce.py" \
      --output "$work/indexes"
  fi

  if stage_check --manifest "$manifests/base.done.json" \
      --input "$sampled" --input "$CONFIG" --input "$UPSTREAM_SHA" \
      --input "$ROOT/src/trustdepth3d" --output "$work/cache/base"; then
    stage_reused=$((stage_reused + 1))
  else
    td3d infer --split debug --variant base --resume --index "$sampled" \
      --cache-root "$work/cache" --config "$CONFIG" --upstream-sha-file "$UPSTREAM_SHA" \
      --failure-jsonl "$work/logs/infer-debug-base-failures.jsonl"
    stage_record --manifest "$manifests/base.done.json" \
      --input "$sampled" --input "$CONFIG" --input "$UPSTREAM_SHA" \
      --input "$ROOT/src/trustdepth3d" --output "$work/cache/base"
  fi

  if stage_check --manifest "$manifests/tta.done.json" \
      --input "$sampled" --input "$CONFIG" --input "$UPSTREAM_SHA" \
      --input "$ROOT/src/trustdepth3d" --output "$work/cache/tta-v1"; then
    stage_reused=$((stage_reused + 1))
  else
    td3d infer --split debug --variant tta-v1 --resume --index "$sampled" \
      --cache-root "$work/cache" --config "$CONFIG" --upstream-sha-file "$UPSTREAM_SHA" \
      --failure-jsonl "$work/logs/infer-debug-tta-v1-failures.jsonl"
    stage_record --manifest "$manifests/tta.done.json" \
      --input "$sampled" --input "$CONFIG" --input "$UPSTREAM_SHA" \
      --input "$ROOT/src/trustdepth3d" --output "$work/cache/tta-v1"
  fi

  if stage_check --manifest "$manifests/tables.done.json" \
      --input "$train_index" --input "$validation_index" \
      --input "$work/cache/base" --input "$work/cache/tta-v1" \
      --input "$CONFIG" --input "$UPSTREAM_SHA" --output "$work/tables"; then
    stage_reused=$((stage_reused + 1))
  else
    mkdir -p "$work/tables"
    td3d build-table --split train --features raw --index "$train_index" \
      --cache-root "$work/cache" --output "$work/tables/train-raw.parquet" \
      --direction "$work/tables/raw-direction.json" --config "$CONFIG" \
      --upstream-sha-file "$UPSTREAM_SHA"
    td3d build-table --split train --features all --index "$train_index" \
      --cache-root "$work/cache" --output "$work/tables/train-features.parquet" \
      --direction "$work/tables/raw-direction.json" --config "$CONFIG" \
      --upstream-sha-file "$UPSTREAM_SHA"
    td3d build-table --split validation --features raw --index "$validation_index" \
      --cache-root "$work/cache" --output "$work/tables/validation-raw.parquet" \
      --direction "$work/tables/raw-direction.json" --config "$CONFIG" \
      --upstream-sha-file "$UPSTREAM_SHA"
    td3d build-table --split validation --features all --index "$validation_index" \
      --cache-root "$work/cache" --output "$work/tables/validation-features.parquet" \
      --direction "$work/tables/raw-direction.json" --config "$CONFIG" \
      --upstream-sha-file "$UPSTREAM_SHA"
    stage_record --manifest "$manifests/tables.done.json" \
      --input "$train_index" --input "$validation_index" \
      --input "$work/cache/base" --input "$work/cache/tta-v1" \
      --input "$CONFIG" --input "$UPSTREAM_SHA" --output "$work/tables"
  fi

  if stage_check --manifest "$manifests/fit.done.json" \
      --input "$work/tables/train-features.parquet" --input "$CONFIG" \
      --input "$UPSTREAM_SHA" --input "$ROOT/src/trustdepth3d/pipelines/fit.py" \
      --output "$work/models" --output "$work/metrics/train-logistic.json"; then
    stage_reused=$((stage_reused + 1))
  else
    mkdir -p "$work/models" "$work/metrics"
    td3d fit-logistic --train-table "$work/tables/train-features.parquet" \
      --output "$work/models/proposed-logistic.joblib" \
      --metrics-output "$work/metrics/train-logistic.json" --config "$CONFIG" \
      --upstream-sha-file "$UPSTREAM_SHA"
    td3d fit-isotonic --train-table "$work/tables/train-features.parquet" \
      --output "$work/models/isotonic-raw.joblib"
    stage_record --manifest "$manifests/fit.done.json" \
      --input "$work/tables/train-features.parquet" --input "$CONFIG" \
      --input "$UPSTREAM_SHA" --input "$ROOT/src/trustdepth3d/pipelines/fit.py" \
      --output "$work/models" --output "$work/metrics/train-logistic.json"
  fi

  if stage_check --manifest "$manifests/evaluate.done.json" \
      --input "$work/tables/validation-features.parquet" \
      --input "$work/tables/validation-raw.parquet" --input "$work/models" \
      --input "$ROOT/src/trustdepth3d/pipelines/evaluate.py" \
      --output "$work/metrics/validation-methods.csv" --output "$work/figures"; then
    stage_reused=$((stage_reused + 1))
  else
    td3d evaluate --split validation --table "$work/tables/validation-features.parquet" \
      --models-dir "$work/models" --proposed-model "$work/models/proposed-logistic.joblib" \
      --output "$work/metrics/validation-methods.csv" --figures-root "$work/figures"
    stage_record --manifest "$manifests/evaluate.done.json" \
      --input "$work/tables/validation-features.parquet" \
      --input "$work/tables/validation-raw.parquet" --input "$work/models" \
      --input "$ROOT/src/trustdepth3d/pipelines/evaluate.py" \
      --output "$work/metrics/validation-methods.csv" --output "$work/figures"
  fi

  if stage_check --manifest "$manifests/pointcloud.done.json" \
      --input "$one_frame_index" --input "$work/cache/base" --input "$CONFIG" \
      --input "$UPSTREAM_SHA" --output "$work/pointcloud/debug-base-one-frame.ply"; then
    stage_reused=$((stage_reused + 1))
  else
    if [[ -f "$work/pointcloud/debug-base-one-frame.ply" ]]; then
      rm "$work/pointcloud/debug-base-one-frame.ply"
    fi
    td3d reconstruct --sequence freiburg1_xyz --method base --coverage 1.0 \
      --output "$work/pointcloud/debug-base-one-frame.ply" --index "$one_frame_index" \
      --cache-root "$work/cache" --config "$CONFIG" --upstream-sha-file "$UPSTREAM_SHA"
    stage_record --manifest "$manifests/pointcloud.done.json" \
      --input "$one_frame_index" --input "$work/cache/base" --input "$CONFIG" \
      --input "$UPSTREAM_SHA" --output "$work/pointcloud/debug-base-one-frame.ply"
  fi

  elapsed=$(( $(date +%s) - started ))
  commit="$(git rev-parse HEAD)"
  if command -v nvidia-smi >/dev/null 2>&1 && \
      gpu_info="$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null)"; then
    :
  else
    gpu_info="unavailable"
  fi
  env -u PYTHONPATH "$PYTHON" -c \
    'import json,sys; from pathlib import Path; p=Path(sys.argv[1]); p.write_text(json.dumps({"schema_version":1,"status":"complete","wall_time_s":int(sys.argv[2]),"git_commit":sys.argv[3],"gpu":sys.argv[4],"stages_reused":int(sys.argv[5]),"stages_total":int(sys.argv[6]),"cache_hit_rate":int(sys.argv[5])/int(sys.argv[6])},indent=2)+"\n")' \
    "$work/reproduction.json" "$elapsed" "$commit" "$gpu_info" "$stage_reused" "$stage_total"
  echo "reproduce-debug complete wall_time_s=$elapsed cache_hits=$stage_reused/$stage_total"
}

run_result_pipeline() {
  local work="$1"
  local train_table="$2"
  local validation_table="$3"
  local validation_raw
  local manifests="$work/manifests"
  validation_raw="$(dirname "$validation_table")/validation-raw.parquet"
  mkdir -p "$manifests" "$work/metrics" "$work/models" "$work/reports"

  if ! stage_check --manifest "$manifests/models.done.json" \
      --input "$train_table" --input "$CONFIG" --input "$UPSTREAM_SHA" \
      --input "$ROOT/src/trustdepth3d/pipelines/fit.py" \
      --output "$work/models/core" --output "$work/metrics/train-logistic.json"; then
    mkdir -p "$work/models/core"
    td3d fit-logistic --train-table "$train_table" \
      --output "$work/models/core/proposed-logistic.joblib" \
      --metrics-output "$work/metrics/train-logistic.json" --config "$CONFIG" \
      --upstream-sha-file "$UPSTREAM_SHA"
    td3d fit-isotonic --train-table "$train_table" \
      --output "$work/models/core/isotonic-raw.joblib"
    stage_record --manifest "$manifests/models.done.json" \
      --input "$train_table" --input "$CONFIG" --input "$UPSTREAM_SHA" \
      --input "$ROOT/src/trustdepth3d/pipelines/fit.py" \
      --output "$work/models/core" --output "$work/metrics/train-logistic.json"
  fi

  if ! stage_check --manifest "$manifests/validation.done.json" \
      --input "$validation_table" --input "$validation_raw" \
      --input "$work/models/core" --input "$ROOT/src/trustdepth3d/pipelines/evaluate.py" \
      --output "$work/metrics/validation-methods.csv" --output "$work/figures/validation"; then
    td3d evaluate --split validation --table "$validation_table" \
      --models-dir "$work/models/core" \
      --proposed-model "$work/models/core/proposed-logistic.joblib" \
      --output "$work/metrics/validation-methods.csv" \
      --figures-root "$work/figures/validation"
    stage_record --manifest "$manifests/validation.done.json" \
      --input "$validation_table" --input "$validation_raw" \
      --input "$work/models/core" --input "$ROOT/src/trustdepth3d/pipelines/evaluate.py" \
      --output "$work/metrics/validation-methods.csv" --output "$work/figures/validation"
  fi

  if ! stage_check --manifest "$manifests/ablations.done.json" \
      --input "$train_table" --input "$validation_table" --input "$CONFIG" \
      --input "$UPSTREAM_SHA" --output "$work/models/ablations" \
      --output "$work/metrics/validation-ablations.csv"; then
    td3d evaluate-ablations --train-table "$train_table" \
      --validation-table "$validation_table" \
      --output "$work/metrics/validation-ablations.csv" \
      --models-dir "$work/models/ablations" --config "$CONFIG" \
      --upstream-sha-file "$UPSTREAM_SHA"
    stage_record --manifest "$manifests/ablations.done.json" \
      --input "$train_table" --input "$validation_table" --input "$CONFIG" \
      --input "$UPSTREAM_SHA" --output "$work/models/ablations" \
      --output "$work/metrics/validation-ablations.csv"
  fi

  if ! stage_check --manifest "$manifests/pointcloud.done.json" \
      --input "$ROOT/artifacts/pointclouds/test" \
      --input "$ROOT/src/trustdepth3d/pipelines/reconstruct.py" \
      --output "$work/metrics/test-pointclouds.csv" --output "$work/figures/pointcloud"; then
    td3d evaluate-3d --split test --pointcloud-dir "$ROOT/artifacts/pointclouds/test" \
      --threshold-m 0.05 --output "$work/metrics/test-pointclouds.csv" \
      --figures-root "$work/figures/pointcloud"
    stage_record --manifest "$manifests/pointcloud.done.json" \
      --input "$ROOT/artifacts/pointclouds/test" \
      --input "$ROOT/src/trustdepth3d/pipelines/reconstruct.py" \
      --output "$work/metrics/test-pointclouds.csv" --output "$work/figures/pointcloud"
  fi

  if ! stage_check --manifest "$manifests/report.done.json" \
      --input "$ROOT/artifacts/metrics/test-methods.csv" \
      --input "$work/metrics/test-pointclouds.csv" \
      --input "$ROOT/artifacts/metrics/test-sensitivity.csv" \
      --input "$ROOT/artifacts/metrics/runtime.csv" \
      --input "$ROOT/artifacts/metrics/failure-case-analysis.csv" \
      --output "$work/reports/failure-cases.md"; then
    td3d report --metrics-2d "$ROOT/artifacts/metrics/test-methods.csv" \
      --metrics-3d "$work/metrics/test-pointclouds.csv" \
      --sensitivity "$ROOT/artifacts/metrics/test-sensitivity.csv" \
      --runtime "$ROOT/artifacts/metrics/runtime.csv" \
      --failure-cases "$ROOT/artifacts/metrics/failure-case-analysis.csv" \
      --output "$work/reports/failure-cases.md"
    stage_record --manifest "$manifests/report.done.json" \
      --input "$ROOT/artifacts/metrics/test-methods.csv" \
      --input "$work/metrics/test-pointclouds.csv" \
      --input "$ROOT/artifacts/metrics/test-sensitivity.csv" \
      --input "$ROOT/artifacts/metrics/runtime.csv" \
      --input "$ROOT/artifacts/metrics/failure-case-analysis.csv" \
      --output "$work/reports/failure-cases.md"
  fi

  env -u PYTHONPATH "$PYTHON" -m trustdepth3d.pipelines.artifact_manifest \
    --root "$ROOT" --output "$ROOT/artifacts/manifest.json"
  echo "reproduce-results complete output=$work"
}

run_results() {
  run_result_pipeline "$ROOT/artifacts/cache/reproduce-results" \
    "$ROOT/artifacts/cache/train-features.parquet" \
    "$ROOT/artifacts/cache/validation-features.parquet"
}

run_from_data() {
  local work="$ROOT/artifacts/cache/reproduce-from-data"
  local split variant index
  mkdir -p "$work/indexes" "$work/manifests"
  td3d data-check --split debug,train,validation,test --raw-root "$ROOT/data/raw/tum"
  for split in debug train validation test; do
    index="$work/indexes/$split-sampled.jsonl"
    td3d sample-frames --split "$split" --output "$index" --config "$CONFIG"
  done
  for variant in base tta-v1; do
    if ! stage_check --manifest "$work/manifests/infer-$variant.done.json" \
        --input "$work/indexes/debug-sampled.jsonl" \
        --input "$work/indexes/train-sampled.jsonl" \
        --input "$work/indexes/validation-sampled.jsonl" \
        --input "$work/indexes/test-sampled.jsonl" \
        --input "$CONFIG" --input "$UPSTREAM_SHA" \
        --input "$ROOT/src/trustdepth3d" --output "$work/cache/$variant"; then
      for split in debug train validation test; do
        index="$work/indexes/$split-sampled.jsonl"
        td3d infer --split "$split" --variant "$variant" --resume --index "$index" \
          --cache-root "$work/cache" --config "$CONFIG" --upstream-sha-file "$UPSTREAM_SHA" \
          --failure-jsonl "$work/logs/infer-$split-$variant-failures.jsonl"
      done
      stage_record --manifest "$work/manifests/infer-$variant.done.json" \
        --input "$work/indexes/debug-sampled.jsonl" \
        --input "$work/indexes/train-sampled.jsonl" \
        --input "$work/indexes/validation-sampled.jsonl" \
        --input "$work/indexes/test-sampled.jsonl" \
        --input "$CONFIG" --input "$UPSTREAM_SHA" \
        --input "$ROOT/src/trustdepth3d" --output "$work/cache/$variant"
    fi
  done
  if ! stage_check --manifest "$work/manifests/tables.done.json" \
      --input "$work/indexes/train-sampled.jsonl" \
      --input "$work/indexes/validation-sampled.jsonl" \
      --input "$work/indexes/test-sampled.jsonl" --input "$work/cache/base" \
      --input "$work/cache/tta-v1" --input "$CONFIG" --input "$UPSTREAM_SHA" \
      --output "$work/tables"; then
    mkdir -p "$work/tables"
    td3d build-table --split train --features raw --index "$work/indexes/train-sampled.jsonl" \
      --cache-root "$work/cache" --output "$work/tables/train-raw.parquet" \
      --direction "$work/tables/raw-direction.json" --config "$CONFIG" \
      --upstream-sha-file "$UPSTREAM_SHA"
    td3d build-table --split train --features all --index "$work/indexes/train-sampled.jsonl" \
      --cache-root "$work/cache" --output "$work/tables/train-features.parquet" \
      --direction "$work/tables/raw-direction.json" --config "$CONFIG" \
      --upstream-sha-file "$UPSTREAM_SHA"
    td3d build-table --split validation --features raw \
      --index "$work/indexes/validation-sampled.jsonl" --cache-root "$work/cache" \
      --output "$work/tables/validation-raw.parquet" \
      --direction "$work/tables/raw-direction.json" --config "$CONFIG" \
      --upstream-sha-file "$UPSTREAM_SHA"
    td3d build-table --split validation --features all \
      --index "$work/indexes/validation-sampled.jsonl" --cache-root "$work/cache" \
      --output "$work/tables/validation-features.parquet" \
      --direction "$work/tables/raw-direction.json" --config "$CONFIG" \
      --upstream-sha-file "$UPSTREAM_SHA"
    td3d build-table --split test --features all --index "$work/indexes/test-sampled.jsonl" \
      --cache-root "$work/cache" --output "$work/tables/test-features.parquet" \
      --direction "$work/tables/raw-direction.json" --config "$CONFIG" \
      --upstream-sha-file "$UPSTREAM_SHA"
    stage_record --manifest "$work/manifests/tables.done.json" \
      --input "$work/indexes/train-sampled.jsonl" \
      --input "$work/indexes/validation-sampled.jsonl" \
      --input "$work/indexes/test-sampled.jsonl" --input "$work/cache/base" \
      --input "$work/cache/tta-v1" --input "$CONFIG" --input "$UPSTREAM_SHA" \
      --output "$work/tables"
  fi
  run_result_pipeline "$work/results" "$work/tables/train-features.parquet" \
    "$work/tables/validation-features.parquet"
}

case "${1:-}" in
  debug)
    run_debug
    ;;
  results)
    run_results
    ;;
  from-data)
    run_from_data
    ;;
  *)
    echo "Usage: scripts/run_all.sh {debug|results|from-data}" >&2
    exit 2
    ;;
esac
