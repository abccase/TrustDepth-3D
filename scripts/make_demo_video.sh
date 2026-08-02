#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
OUTPUT="${TD3D_DEMO_OUTPUT:-$ROOT/artifacts/reports/trustdepth3d-demo.mp4}"
FINAL_RESULTS="$ROOT/artifacts/reports/final-results.md"
FEATURES="$ROOT/artifacts/figures/day15-17/freiburg1_xyz-1305031102.175304-features.png"
RELIABILITY="$ROOT/artifacts/figures/day21/test-methods/proposed-logistic/pooled.png"
POINTCLOUD="$ROOT/artifacts/figures/day24/fr3-sitting-static-gt-base-open3d.png"
FONT="/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
WIDTH=1920
HEIGHT=1080
FPS=30
CODEC=h264
DURATIONS=(8 12 15 20 13 7)

require_inputs() {
  command -v ffmpeg >/dev/null
  command -v ffprobe >/dev/null
  local path
  for path in "$FINAL_RESULTS" "$FEATURES" "$RELIABILITY" "$POINTCLOUD" "$FONT"; do
    if [[ ! -s "$path" ]]; then
      echo "demo preflight failed: missing or empty input: $path" >&2
      return 1
    fi
  done
}

timeline_total() {
  local total=0
  local duration
  for duration in "${DURATIONS[@]}"; do
    total=$((total + duration))
  done
  printf '%s\n' "$total"
}

preflight() {
  require_inputs
  local duration
  duration="$(timeline_total)"
  if [[ "$duration" -lt 60 || "$duration" -gt 90 ]]; then
    echo "demo preflight failed: duration outside 60-90 seconds: $duration" >&2
    return 1
  fi
  printf 'demo-check duration_s=%s resolution=%sx%s fps=%s codec=%s segments=%s\n' \
    "$duration" "$WIDTH" "$HEIGHT" "$FPS" "$CODEC" "${#DURATIONS[@]}"
}

if [[ "${1:-}" == "--check" ]]; then
  preflight
  exit 0
fi
if [[ $# -ne 0 ]]; then
  echo "usage: bash scripts/make_demo_video.sh [--check]" >&2
  exit 2
fi

preflight
WORK="$(mktemp -d "${TMPDIR:-/tmp}/td3d-demo.XXXXXX")"
trap 'rm -rf -- "$WORK"' EXIT
mkdir -p "$(dirname "$OUTPUT")"

make_card() {
  local duration="$1"
  local text_path="$2"
  local output_path="$3"
  local font_size="${4:-54}"
  ffmpeg -hide_banner -loglevel error -y \
    -f lavfi -i "color=c=0x0b1020:s=${WIDTH}x${HEIGHT}:r=${FPS}:d=${duration}" \
    -vf "drawtext=fontfile=${FONT}:textfile=${text_path}:fontcolor=white:fontsize=${font_size}:line_spacing=20:x=(w-text_w)/2:y=(h-text_h)/2" \
    -an -c:v libx264 -preset veryfast -crf 20 -pix_fmt yuv420p -r "$FPS" \
    -t "$duration" "$output_path"
}

make_image_segment() {
  local duration="$1"
  local input_path="$2"
  local caption_path="$3"
  local output_path="$4"
  ffmpeg -hide_banner -loglevel error -y -loop 1 -framerate "$FPS" -i "$input_path" \
    -vf "scale=${WIDTH}:900:force_original_aspect_ratio=decrease,pad=${WIDTH}:${HEIGHT}:(ow-iw)/2:0:color=0x0b1020,drawbox=x=0:y=900:w=${WIDTH}:h=180:color=0x0b1020:t=fill,drawtext=fontfile=${FONT}:textfile=${caption_path}:fontcolor=white:fontsize=38:line_spacing=10:x=(w-text_w)/2:y=930" \
    -an -c:v libx264 -preset veryfast -crf 20 -pix_fmt yuv420p -r "$FPS" \
    -t "$duration" "$output_path"
}

printf '%s\n' \
  'TrustDepth-3D' \
  'Cross-frame bad-depth probabilities for frozen UniDepthV2' \
  'Reliable 3D filtering without backbone retraining' >"$WORK/title.txt"
printf '%s\n' \
  'UniDepthV2 depth + image-relative confidence' \
  'Six deployable pixel features; no ground truth at inference' >"$WORK/features.txt"
printf '%s\n' \
  'Flip and resolution TTA expose prediction disagreement' \
  'Train-only logistic calibration outputs p_bad' >"$WORK/reliability.txt"
printf '%s\n' \
  'Risk-based rejection removes unreliable 3D points' \
  'Depth values remain unchanged; fusion is deterministic' >"$WORK/pointcloud.txt"

PROPOSED_2D="$(awk -F'|' '$2 ~ /proposed-logistic/ {for(i=2;i<=8;i++) gsub(/^ +| +$/, "", $i); print $3 "|" $6 "|" $7 "|" $8; exit}' "$FINAL_RESULTS")"
PROPOSED_3D="$(awk -F'|' '$2 ~ /proposed-logistic/ {seen++; if(seen==2) {for(i=2;i<=6;i++) gsub(/^ +| +$/, "", $i); print $3 "|" $4 "|" $5 "|" $6; exit}}' "$FINAL_RESULTS")"
if [[ -z "$PROPOSED_2D" || -z "$PROPOSED_3D" ]]; then
  echo "demo generation failed: canonical proposed result rows not found" >&2
  exit 1
fi
IFS='|' read -r AUROC AUSE ECE BRIER <<<"$PROPOSED_2D"
IFS='|' read -r COVERAGE PRECISION RECALL FSCORE <<<"$PROPOSED_3D"
printf '%s\n' \
  'Held-out TUM RGB-D results' \
  "Ranking: AUROC $AUROC   AUSE $AUSE" \
  "Calibration: ECE $ECE   Brier $BRIER" \
  "At $COVERAGE coverage: precision $PRECISION   recall $RECALL" \
  "3D F-score $FSCORE" \
  'TTA ranks slightly better; proposed calibration is much better' >"$WORK/results.txt"
printf '%s\n' \
  'Measured boundaries' \
  'Indoor TUM only | ground-truth poses' \
  'Four-pass TTA | domain shift risk' \
  'github.com/abccase/TrustDepth-3D' >"$WORK/close.txt"

make_card "${DURATIONS[0]}" "$WORK/title.txt" "$WORK/segment-01.mp4"
make_image_segment "${DURATIONS[1]}" "$FEATURES" "$WORK/features.txt" "$WORK/segment-02.mp4"
make_image_segment "${DURATIONS[2]}" "$RELIABILITY" "$WORK/reliability.txt" "$WORK/segment-03.mp4"
make_image_segment "${DURATIONS[3]}" "$POINTCLOUD" "$WORK/pointcloud.txt" "$WORK/segment-04.mp4"
make_card "${DURATIONS[4]}" "$WORK/results.txt" "$WORK/segment-05.mp4" 42
make_card "${DURATIONS[5]}" "$WORK/close.txt" "$WORK/segment-06.mp4" 50

for segment in "$WORK"/segment-*.mp4; do
  printf "file '%s'\n" "$segment" >>"$WORK/concat.txt"
done
TEMP_OUTPUT="$OUTPUT.tmp.mp4"
ffmpeg -hide_banner -loglevel error -y -f concat -safe 0 -i "$WORK/concat.txt" \
  -an -c copy -movflags +faststart "$TEMP_OUTPUT"
mv -f -- "$TEMP_OUTPUT" "$OUTPUT"
printf 'demo-video output=%s duration_s=%s resolution=%sx%s fps=%s codec=%s\n' \
  "$OUTPUT" "$(timeline_total)" "$WIDTH" "$HEIGHT" "$FPS" "$CODEC"
