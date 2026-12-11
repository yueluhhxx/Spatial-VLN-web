#!/usr/bin/env bash
set -euo pipefail

TASK="${1:?usage: run_ablation_ppu.sh core400|mechanism210}"
EXP=/mnt/oss/project/navid/llmnav/yl_nav/llmnav/nav_26113_ablation_20261120
SOURCE="$EXP/../SpatialVLN_original_v8_20261102"
KEY_FILE=/mnt/home/yuelu/.secrets/nav_26113_tianpengju_api_key
HABITAT_PYTHON=/mnt/home/yuelu/miniforge3/envs/habitat/bin/python
HABITAT_PREFIX=/mnt/home/yuelu/miniforge3/envs/habitat
MODEL=qwen3.7-max
case "$TASK" in
  core400)
    ARMS=(M0 M1 M2 M3)
    MANIFEST="$SOURCE/datasets/opennav100/official100_manifest.json"
    EXPECTED=100 ;;
  mechanism210)
    ARMS=(S1 S2 S3 E1 E2 E3 E4)
    MANIFEST="$EXP/manifests/mechanism30.json"
    EXPECTED=30 ;;
  *) echo "unknown task: $TASK" >&2; exit 2 ;;
esac

fail() { echo "preflight_error=$1" >&2; exit 2; }
[[ -f "$MANIFEST" && -x "$HABITAT_PYTHON" && -r "$KEY_FILE" ]] || fail missing_input_or_runtime
[[ -d "$SOURCE/eval_runtime/assets/models" && -d "$SOURCE/eval_runtime/assets/vendor" ]] || fail missing_assets
[[ -d /mnt/oss/project/navid/llmnav/scene_dataset/mp3d ]] || fail missing_scenes
[[ -f "$EXP/code_galbot/spatialvln/runner.py" ]] || fail missing_experiment_source
command -v python >/dev/null || fail missing_ppu_python

RUN_STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
JOB_ID="${PAI_JOB_ID:-${DLC_JOB_ID:-local}}"
LOCAL_ROOT="/tmp/nav-26113-${TASK}-${JOB_ID}-${RUN_STAMP}"
mkdir -m 700 "$LOCAL_ROOT"
PPU_OVERLAY="$LOCAL_ROOT/py312"
mkdir -m 700 "$PPU_OVERLAY"
python -m pip install --no-cache-dir --no-deps --target "$PPU_OVERLAY" \
  transformers==4.36.2 tokenizers==0.15.2 safetensors==0.5.3 \
  timm==0.4.12 fairscale==0.4.13 einops==0.6.1 accelerate==0.21.0 \
  addict==2.4.0 yapf==0.40.2 termcolor==2.4.0
PERCEPTION_PYTHON="$LOCAL_ROOT/perception-python"
sed "s|__OVERLAY__|$PPU_OVERLAY|g" > "$PERCEPTION_PYTHON" <<'SH'
#!/usr/bin/env bash
export PYTHONNOUSERSITE=1
export PYTHONPATH="__OVERLAY__${PYTHONPATH:+:$PYTHONPATH}"
exec python "$@"
SH
chmod 700 "$PERCEPTION_PYTHON"

export SPATIALVLN_API_KEY
IFS= read -r SPATIALVLN_API_KEY < "$KEY_FILE" || fail unreadable_credential
[[ -n "$SPATIALVLN_API_KEY" ]] || fail empty_credential
export SPATIALVLN_API_URL=https://llm-gateway.galbot.com/v1/responses
export SPATIALVLN_DATA_ROOT="$LOCAL_ROOT"
export SPATIALVLN_ASSETS="$SOURCE/eval_runtime/assets"
export SPATIALVLN_WAYPOINT_WEIGHTS="$SPATIALVLN_ASSETS/models/waypoint"
export SPATIALVLN_PYTHON="$HABITAT_PYTHON"
export SPATIALVLN_PERCEPTION_PYTHON="$PERCEPTION_PYTHON"
export SPATIALVLN_PERCEPTION_GPUS=0,1,2,3,4,5,6,7
export SPATIALVLN_SIM_GPU=-1
export SPATIALVLN_WAYPOINT_DEVICE=cpu
export SPATIALVLN_WORKERS=8
export SPATIALVLN_BATCH_SIZE=1
export SPATIALVLN_ATTENTION=eager
export SPATIALVLN_INFERENCE_OPTIMIZATIONS=0
export SPATIALVLN_FIXED_KV_CACHE=0
export SPATIALVLN_FP32_K_CACHE=0
export HABITAT_SIM_SOFTWARE_RENDERING=1
export GALLIUM_DRIVER=llvmpipe
export EGL_PLATFORM=surfaceless
export __EGL_VENDOR_LIBRARY_FILENAMES="$HABITAT_PREFIX/share/glvnd/egl_vendor.d/50_mesa.json"
export LIBGL_DRIVERS_PATH="$HABITAT_PREFIX/lib/dri"
export LD_LIBRARY_PATH="$HABITAT_PREFIX/lib:/usr/local/PPU_SDK/CUDA_SDK/lib64:/usr/local/PPU_SDK/lib:/usr/local/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false

"$HABITAT_PYTHON" - "$MANIFEST" "$EXPECTED" <<'PY'
import hashlib, json, pathlib, sys
manifest = json.loads(pathlib.Path(sys.argv[1]).read_text())
ids = [str(value) for value in manifest["episode_ids"]]
assert len(ids) == len(set(ids)) == int(sys.argv[2])
assert hashlib.sha256(("\n".join(ids) + "\n").encode()).hexdigest() == manifest.get("episode_ids_sha256", hashlib.sha256(("\n".join(ids) + "\n").encode()).hexdigest())
PY

RESULT_ROOT="$EXP/eval_results"
mkdir -p "$RESULT_ROOT"
for ARM in "${ARMS[@]}"; do
  EXTRA_ARGS=()
  IMPORT_SOURCE=""
  if [[ "$TASK:$ARM" == core400:M0 ]]; then
    IMPORT_SOURCE="$RESULT_ROOT/core400_M0_qwen37max_8ppu_dlczcwnij9vshjh3_20261120T011928Z"
  elif [[ "$TASK:$ARM" == mechanism210:S1 ]]; then
    IMPORT_SOURCE="$RESULT_ROOT/mechanism210_S1_qwen37max_8ppu_dlczwvua31hksbny_20261120T011933Z"
  fi
  if [[ -n "$IMPORT_SOURCE" ]]; then
    "$HABITAT_PYTHON" - "$IMPORT_SOURCE/config.json" "$ARM" "$MODEL" <<'PY' || fail incompatible_import
import json, pathlib, sys
config = json.loads(pathlib.Path(sys.argv[1]).read_text())
assert config.get("ablation_arm") == sys.argv[2]
assert config.get("model") == sys.argv[3]
PY
    for source_file in "$EXP"/code_galbot/spatialvln/*.py; do
      cmp -s "$source_file" "$IMPORT_SOURCE/source/spatialvln/${source_file##*/}" || fail import_source_changed
    done
    EXTRA_ARGS=(--import-completed-from "$IMPORT_SOURCE")
  fi
  NAME="${TASK}_${ARM}_qwen37max_8ppu_${JOB_ID}_${RUN_STAMP}"
  OUTPUT="$LOCAL_ROOT/$NAME"
  export SPATIALVLN_CACHE_PATH="$LOCAL_ROOT/perception.sqlite"
  export SPATIALVLN_PORT=20100
  [[ ! -e "$RESULT_ROOT/$NAME" ]] || fail result_name_collision
  printf 'arm_start task=%s arm=%s requested=%s utc=%s\n' "$TASK" "$ARM" "$EXPECTED" "$(date -u +%FT%TZ)"
  status=0
  bash "$EXP/run_galbot_eval.sh" "$MODEL" "$MANIFEST" "$OUTPUT" \
    --ablation-arm "$ARM" --api-retry-wait-seconds 1800 \
    --api-retry-timeout-seconds 60 "${EXTRA_ARGS[@]}" || status=$?
  check_status=0
  "$HABITAT_PYTHON" - "$OUTPUT" "$MANIFEST" "$MODEL" "$ARM" "$EXPECTED" <<'PY' || check_status=$?
import json, pathlib, sys
out, manifest_path, model, arm, expected = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3], sys.argv[4], int(sys.argv[5])
ids = [str(value) for value in json.loads(manifest_path.read_text())["episode_ids"]]
summary = json.loads((out / "summary.json").read_text())
config = json.loads((out / "config.json").read_text())
complete = {path.parent.name for path in out.glob("episodes/*/result.json")}
checks = {"requested": summary.get("requested") == expected,
          "completed": summary.get("completed") == expected,
          "evaluation_complete": summary.get("evaluation_complete") is True,
          "no_errors": summary.get("errors") == [],
          "episode_ids": complete == set(ids),
          "model": config.get("model") == model,
          "ablation_arm": config.get("ablation_arm") == arm,
          "manifest": config.get("manifest", {}).get("episode_ids") == ids}
(out / "completion_check.json").write_text(json.dumps({"checks": checks, "passed": all(checks.values())}, indent=2) + "\n")
if not all(checks.values()):
    raise SystemExit(3)
PY
  staging="$RESULT_ROOT/.uploading-$NAME"
  mkdir "$staging"
  cp -a "$OUTPUT"/. "$staging"/
  mv "$staging" "$RESULT_ROOT/$NAME"
  printf 'arm_published task=%s arm=%s path=%s status=%s check=%s\n' \
    "$TASK" "$ARM" "$RESULT_ROOT/$NAME" "$status" "$check_status"
  (( status == 0 && check_status == 0 )) || exit 3
done
unset SPATIALVLN_API_KEY
printf 'task_complete task=%s arms=%s utc=%s\n' "$TASK" "${#ARMS[@]}" "$(date -u +%FT%TZ)"
