#!/usr/bin/env bash
set -euo pipefail
SPATIALVLN_FAST_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SPATIALVLN_FAST_DATA="${SPATIALVLN_DATA_ROOT:-/raid/data/lu_ckpt/spatialvln}"
export SPATIALVLN_OUTPUT="${SPATIALVLN_OUTPUT:-$SPATIALVLN_FAST_DATA/runs/fixed20_speed_v7_reproduction}"
export SPATIALVLN_CACHE_PATH="${SPATIALVLN_CACHE_PATH:-$SPATIALVLN_OUTPUT/perception.sqlite}"
export SPATIALVLN_ATTENTION="${SPATIALVLN_ATTENTION:-flash_prefill}"
export SPATIALVLN_INFERENCE_OPTIMIZATIONS="${SPATIALVLN_INFERENCE_OPTIMIZATIONS:-1}"
export SPATIALVLN_FIXED_KV_CACHE="${SPATIALVLN_FIXED_KV_CACHE:-1}"
export SPATIALVLN_FP32_K_CACHE="${SPATIALVLN_FP32_K_CACHE:-0}"
export SPATIALVLN_BATCH_SIZE="${SPATIALVLN_BATCH_SIZE:-12}"
# Keep the original full filter and joint memories. Experimental language
# protocols are not part of this preset. GPU/worker choices remain explicit,
# including SPATIALVLN_REGION_GPUS for optional regional SpatialBot replicas.
# Default to v7. Experimental v8 reproduction requires explicit
# SPATIALVLN_FP32_K_CACHE=1, SPATIALVLN_REGION_GPUS and a fresh output path;
# its timing result has not established preservation of navigation quality.
exec bash "$SPATIALVLN_FAST_ROOT/scripts/run_eval.sh" --staged-perception --api-direct "$@"
