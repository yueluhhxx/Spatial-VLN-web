#!/usr/bin/env bash
set -euo pipefail

if (( $# < 3 )); then
  echo "usage: $0 MODEL MANIFEST OUTPUT [RUNNER_ARGS...]" >&2
  exit 2
fi
if [[ -z "${SPATIALVLN_API_KEY:-${GALBOT_API_KEY:-${ARK_API_KEY:-}}}" ]]; then
  echo "Set SPATIALVLN_API_KEY, GALBOT_API_KEY, or ARK_API_KEY at runtime." >&2
  exit 2
fi

BUNDLE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SOURCE_BUNDLE="$(cd "$BUNDLE_DIR/../SpatialVLN_original_v8_20261102" && pwd)"
MODEL="$1"
MANIFEST="$2"
OUTPUT="$3"
shift 3

export SPATIALVLN_DATA_ROOT="${SPATIALVLN_DATA_ROOT:-/opt/spatialvln}"
export SPATIALVLN_ASSETS="${SPATIALVLN_ASSETS:-/opt/spatialvln/assets}"
export SPATIALVLN_WAYPOINT_WEIGHTS="${SPATIALVLN_WAYPOINT_WEIGHTS:-/opt/spatialvln/assets/models/waypoint}"
export SPATIALVLN_PYTHON="${SPATIALVLN_PYTHON:-/opt/conda/envs/spatialvln/bin/python}"
export SPATIALVLN_PERCEPTION_PYTHON="${SPATIALVLN_PERCEPTION_PYTHON:-$SPATIALVLN_PYTHON}"
export SPATIALVLN_API_URL="${SPATIALVLN_API_URL:-https://llm-gateway.galbot.com/v1/responses}"
export PYTHONPATH="$BUNDLE_DIR/code_galbot:$SOURCE_BUNDLE/dependencies/habitat-lab"

# Defaults preserve the validated one-card development run. DLC launchers may
# override these values to use multiple isolated perception services while the
# simulator/waypoint workers share a separately selected device.
export SPATIALVLN_OUTPUT="$OUTPUT"
export SPATIALVLN_PERCEPTION_GPUS="${SPATIALVLN_PERCEPTION_GPUS:-0}"
if [[ -z "${SPATIALVLN_REGION_GPUS:-}" ]]; then
  unset SPATIALVLN_REGION_GPUS
fi
export SPATIALVLN_SIM_GPU="${SPATIALVLN_SIM_GPU:-0}"
export SPATIALVLN_WAYPOINT_DEVICE="${SPATIALVLN_WAYPOINT_DEVICE:-cuda:$SPATIALVLN_SIM_GPU}"
export SPATIALVLN_WORKERS="${SPATIALVLN_WORKERS:-1}"
export SPATIALVLN_PORT="${SPATIALVLN_PORT:-19140}"
export SPATIALVLN_ATTENTION="${SPATIALVLN_ATTENTION:-flash_prefill}"
export SPATIALVLN_BATCH_SIZE="${SPATIALVLN_BATCH_SIZE:-4}"
export SPATIALVLN_INFERENCE_OPTIMIZATIONS="${SPATIALVLN_INFERENCE_OPTIMIZATIONS:-1}"
export SPATIALVLN_FIXED_KV_CACHE="${SPATIALVLN_FIXED_KV_CACHE:-1}"
export SPATIALVLN_FP32_K_CACHE="${SPATIALVLN_FP32_K_CACHE:-1}"
export SPATIALVLN_CACHE_PATH="${SPATIALVLN_CACHE_PATH:-/opt/spatialvln/cache/perception.sqlite}"

exec bash "$BUNDLE_DIR/code_galbot/scripts/run_eval.sh" \
  --staged-perception --api-direct \
  --manifest "$MANIFEST" \
  --dataset "$SOURCE_BUNDLE/datasets/opennav100/OpenNav_R2R-CE_100_bertidx.json.gz" \
  --scene-root /mnt/oss/project/navid/llmnav/scene_dataset \
  --model "$MODEL" "$@"
