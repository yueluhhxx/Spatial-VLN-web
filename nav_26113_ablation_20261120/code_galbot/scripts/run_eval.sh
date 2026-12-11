#!/usr/bin/env bash
set -euo pipefail
SPATIALVLN_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SPATIALVLN_DATA="${SPATIALVLN_DATA_ROOT:-/raid/data/lu_ckpt/spatialvln}"
SPATIALVLN_PYTHON="${SPATIALVLN_PYTHON:-$SPATIALVLN_DATA/envs/spatialvln/bin/python}"
SPATIALVLN_PERCEPTION_PYTHON="${SPATIALVLN_PERCEPTION_PYTHON:-$SPATIALVLN_PYTHON}"
SPATIALVLN_OUTPUT="${SPATIALVLN_OUTPUT:-$SPATIALVLN_DATA/runs/fixed20}"
SPATIALVLN_PORT="${SPATIALVLN_PORT:-18765}"
SPATIALVLN_PERCEPTION_GPUS="${SPATIALVLN_PERCEPTION_GPUS:-${SPATIALVLN_PERCEPTION_GPU:-4}}"
SPATIALVLN_SIM_GPU="${SPATIALVLN_SIM_GPU:-5}"
SPATIALVLN_WAYPOINT_DEVICE="${SPATIALVLN_WAYPOINT_DEVICE:-cuda:$SPATIALVLN_SIM_GPU}"
SPATIALVLN_WORKERS="${SPATIALVLN_WORKERS:-4}"
SPATIALVLN_BATCH_SIZE="${SPATIALVLN_BATCH_SIZE:-4}"
SPATIALVLN_MODEL_ROOT="${SPATIALVLN_MODEL_ROOT:-${SPATIALVLN_ASSETS:-$SPATIALVLN_DATA}/models}"
export SPATIALVLN_ATTENTION="${SPATIALVLN_ATTENTION:-eager}"
export SPATIALVLN_INFERENCE_OPTIMIZATIONS="${SPATIALVLN_INFERENCE_OPTIMIZATIONS:-0}"
export SPATIALVLN_FIXED_KV_CACHE="${SPATIALVLN_FIXED_KV_CACHE:-0}"
export SPATIALVLN_FP32_K_CACHE="${SPATIALVLN_FP32_K_CACHE:-0}"
SPATIALVLN_RUNTIME_ARGS=(--attention-backend "$SPATIALVLN_ATTENTION" --perception-batch-size "$SPATIALVLN_BATCH_SIZE")
case "$SPATIALVLN_INFERENCE_OPTIMIZATIONS" in
  1) SPATIALVLN_RUNTIME_ARGS+=(--inference-optimizations) ;;
  0) SPATIALVLN_RUNTIME_ARGS+=(--no-inference-optimizations) ;;
  *) echo 'SPATIALVLN_INFERENCE_OPTIMIZATIONS must be 0 or 1' >&2; exit 2 ;;
esac
case "$SPATIALVLN_FIXED_KV_CACHE" in
  1) SPATIALVLN_RUNTIME_ARGS+=(--fixed-kv-cache) ;;
  0) SPATIALVLN_RUNTIME_ARGS+=(--no-fixed-kv-cache) ;;
  *) echo 'SPATIALVLN_FIXED_KV_CACHE must be 0 or 1' >&2; exit 2 ;;
esac
case "$SPATIALVLN_FP32_K_CACHE" in
  1)
    if [[ "$SPATIALVLN_FIXED_KV_CACHE" != 1 || "$SPATIALVLN_ATTENTION" != flash_prefill ]]; then
      echo 'FP32 K cache requires fixed KV and flash_prefill' >&2; exit 2
    fi
    SPATIALVLN_RUNTIME_ARGS+=(--fp32-k-cache) ;;
  0) SPATIALVLN_RUNTIME_ARGS+=(--no-fp32-k-cache) ;;
  *) echo 'SPATIALVLN_FP32_K_CACHE must be 0 or 1' >&2; exit 2 ;;
esac
IFS=',' read -r -a SPATIALVLN_GPU_ARRAY <<< "$SPATIALVLN_PERCEPTION_GPUS"
SPATIALVLN_REGION_ARRAY=()
SPATIALVLN_REGION_DEVICES=()
if [[ -n "${SPATIALVLN_REGION_GPUS:-}" ]]; then
  if [[ ! "$SPATIALVLN_REGION_GPUS" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
    echo 'SPATIALVLN_REGION_GPUS must contain explicit comma-separated CUDA indices' >&2; exit 2
  fi
  IFS=',' read -r -a SPATIALVLN_REGION_ARRAY <<< "$SPATIALVLN_REGION_GPUS"
  if [[ "${#SPATIALVLN_REGION_ARRAY[@]}" != "${#SPATIALVLN_GPU_ARRAY[@]}" ]]; then
    echo 'Provide exactly one auxiliary region GPU per primary perception GPU' >&2; exit 2
  fi
  for SPATIALVLN_INDEX in "${!SPATIALVLN_GPU_ARRAY[@]}"; do
    if [[ "${SPATIALVLN_REGION_ARRAY[$SPATIALVLN_INDEX]}" == "${SPATIALVLN_GPU_ARRAY[$SPATIALVLN_INDEX]}" ]]; then
      echo 'Auxiliary region device must differ from its primary perception device' >&2; exit 2
    fi
    SPATIALVLN_REGION_DEVICES+=("cuda:${SPATIALVLN_REGION_ARRAY[$SPATIALVLN_INDEX]}")
  done
  SPATIALVLN_REGION_LIST="$(IFS=','; echo "${SPATIALVLN_REGION_DEVICES[*]}")"
  SPATIALVLN_RUNTIME_ARGS+=(--region-devices "$SPATIALVLN_REGION_LIST")
fi
SPATIALVLN_RESUME=0
for SPATIALVLN_ARG in "$@"; do
  SPATIALVLN_OPTION="${SPATIALVLN_ARG%%=*}"
  # argparse accepts unique long-option prefixes, including --o and --out=DIR.
  if [[ "$SPATIALVLN_OPTION" == --?* && --output == "$SPATIALVLN_OPTION"* ]]; then
    echo 'Set SPATIALVLN_OUTPUT; do not pass --output or an abbreviation to this launcher' >&2
    exit 2
  fi
  if [[ "$SPATIALVLN_ARG" == --resume ]]; then SPATIALVLN_RESUME=1; fi
done
command -v flock >/dev/null || { echo 'This launcher requires flock' >&2; exit 2; }
if [[ "$SPATIALVLN_RESUME" == 1 ]]; then
  if [[ ! -f "$SPATIALVLN_OUTPUT/config.json" ]]; then
    echo 'Resume requires an existing frozen config.json; use the full --resume flag' >&2
    exit 2
  fi
elif [[ -e "$SPATIALVLN_OUTPUT" || -L "$SPATIALVLN_OUTPUT" ]]; then
  echo 'Output already exists; choose a fresh SPATIALVLN_OUTPUT or explicit --resume' >&2
  exit 2
else
  mkdir -p "$(dirname "$SPATIALVLN_OUTPUT")"
  # Atomic creation prevents two fresh invocations from claiming one directory.
  mkdir "$SPATIALVLN_OUTPUT"
fi
exec {SPATIALVLN_LOCK_FD}>>"$SPATIALVLN_OUTPUT/.launcher.lock"
if ! flock -n "$SPATIALVLN_LOCK_FD"; then
  echo 'Another launcher owns this output directory' >&2
  exit 2
fi
cd "$SPATIALVLN_ROOT"
SPATIALVLN_INVOCATION="$(date -u +%Y%m%dT%H%M%SZ)-$$"
printf '\nlauncher invocation %s resume=%s\n' "$SPATIALVLN_INVOCATION" "$SPATIALVLN_RESUME" >> "$SPATIALVLN_OUTPUT/evaluation.log"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export HABITAT_SIM_LOG=quiet MAGNUM_LOG=quiet
export GLOG_minloglevel=2
SPATIALVLN_SERVICE_PIDS=()
SPATIALVLN_SERVICE_PORTS=()
SPATIALVLN_CACHE_ARGS=()
if [[ -n "${SPATIALVLN_CACHE_PATH:-}" ]]; then
  SPATIALVLN_CACHE_ARGS=(--cache-path "$SPATIALVLN_CACHE_PATH")
fi
spatialvln_cleanup() {
  SPATIALVLN_EXIT_STATUS=$?
  for SPATIALVLN_PID in "${SPATIALVLN_SERVICE_PIDS[@]}"; do
    # jobs lists only children still owned by this shell; never signal a port owner
    # or a PID that has already exited and might have been reused.
    if [[ " $(jobs -pr | tr '\n' ' ') " == *" $SPATIALVLN_PID "* ]]; then
      kill "$SPATIALVLN_PID" 2>/dev/null || true
    fi
  done
  return "$SPATIALVLN_EXIT_STATUS"
}
trap spatialvln_cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
for SPATIALVLN_INDEX in "${!SPATIALVLN_GPU_ARRAY[@]}"; do
  SPATIALVLN_THIS_PORT=$((SPATIALVLN_PORT+SPATIALVLN_INDEX))
  SPATIALVLN_REGION_ARGS=()
  if [[ "${#SPATIALVLN_REGION_DEVICES[@]}" -gt 0 ]]; then
    SPATIALVLN_REGION_ARGS=(--region-device "${SPATIALVLN_REGION_DEVICES[$SPATIALVLN_INDEX]}")
  fi
  printf '\nlauncher invocation %s resume=%s\n' "$SPATIALVLN_INVOCATION" "$SPATIALVLN_RESUME" >> "$SPATIALVLN_OUTPUT/perception_$SPATIALVLN_INDEX.log"
  "$SPATIALVLN_PERCEPTION_PYTHON" -m spatialvln.perception_service --device "cuda:${SPATIALVLN_GPU_ARRAY[$SPATIALVLN_INDEX]}" \
    --port "$SPATIALVLN_THIS_PORT" --batch-size "$SPATIALVLN_BATCH_SIZE" \
    --model-root "$SPATIALVLN_MODEL_ROOT" \
    "${SPATIALVLN_CACHE_ARGS[@]}" "${SPATIALVLN_REGION_ARGS[@]}" {SPATIALVLN_LOCK_FD}>&- >> "$SPATIALVLN_OUTPUT/perception_$SPATIALVLN_INDEX.log" 2>&1 &
  SPATIALVLN_SERVICE_PID=$!
  SPATIALVLN_SERVICE_PIDS+=("$SPATIALVLN_SERVICE_PID")
  SPATIALVLN_SERVICE_PORTS+=("$SPATIALVLN_THIS_PORT")
  "$SPATIALVLN_PERCEPTION_PYTHON" - "$SPATIALVLN_THIS_PORT" "$SPATIALVLN_SERVICE_PID" {SPATIALVLN_LOCK_FD}>&- <<'PY'
import os, sys, time, requests
session = requests.Session()
session.trust_env = False
for _ in range(120):
    try:
        os.kill(int(sys.argv[2]), 0)
        response = session.get('http://127.0.0.1:'+sys.argv[1]+'/health', timeout=2)
        response.raise_for_status()
        if response.json().get('pid') != int(sys.argv[2]):
            raise SystemExit('Port is already owned by a different perception service; choose SPATIALVLN_PORT')
        print('Perception ready:', response.json(), flush=True)
        break
    except ProcessLookupError:
        raise SystemExit('Perception failed to initialize; inspect perception.log')
    except requests.RequestException:
        time.sleep(2)
else:
    raise SystemExit('Perception initialization timeout; inspect perception.log')
PY
done
SPATIALVLN_PORT_LIST="$(IFS=','; echo "${SPATIALVLN_SERVICE_PORTS[*]}")"
"$SPATIALVLN_PYTHON" -m spatialvln.runner --output "$SPATIALVLN_OUTPUT" \
  --gpu "$SPATIALVLN_SIM_GPU" --workers "$SPATIALVLN_WORKERS" \
  --waypoint-device "$SPATIALVLN_WAYPOINT_DEVICE" \
  "${SPATIALVLN_RUNTIME_ARGS[@]}" \
  --perception-ports "$SPATIALVLN_PORT_LIST" "$@" {SPATIALVLN_LOCK_FD}>&- 2>&1 | tee -a "$SPATIALVLN_OUTPUT/evaluation.log" {SPATIALVLN_LOCK_FD}>&-
