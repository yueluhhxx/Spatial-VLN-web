#!/usr/bin/env bash
set -euo pipefail

# Clone the site's known-good Habitat-Sim 0.1.7 binary environment. Keep the
# actual environment and pip cache on the requested data volume.
SPATIALVLN_DATA_ROOT="${SPATIALVLN_DATA_ROOT:-/raid/data/lu_ckpt/spatialvln}"
SPATIALVLN_ENV_PREFIX="${SPATIALVLN_ENV_PREFIX:-$SPATIALVLN_DATA_ROOT/envs/spatialvln}"
SPATIALVLN_SOURCE_ENV="${SPATIALVLN_SOURCE_ENV:-/home/vlmnav/anaconda3/envs/vlnce_navid}"
SPATIALVLN_CONDA_BASE="$(conda info --base)"
mkdir -p "$SPATIALVLN_DATA_ROOT"
if [[ ! -x "$SPATIALVLN_ENV_PREFIX/bin/python" ]]; then
  conda create --prefix "$SPATIALVLN_ENV_PREFIX" --clone "$SPATIALVLN_SOURCE_ENV" --offline --yes
fi
if [[ ! -e "$SPATIALVLN_CONDA_BASE/envs/spatialvln" ]]; then
  ln -s "$SPATIALVLN_ENV_PREFIX" "$SPATIALVLN_CONDA_BASE/envs/spatialvln"
fi
PIP_CACHE_DIR="$SPATIALVLN_DATA_ROOT/cache/pip" "$SPATIALVLN_ENV_PREFIX/bin/python" -m pip install \
  'transformers==4.36.2' 'timm==0.4.12' scipy fairscale huggingface_hub safetensors 'accelerate<1' 'fastdtw==0.3.4' \
  'addict==2.4.0' 'yapf==0.40.2' 'pycocotools==2.0.7'
"$SPATIALVLN_ENV_PREFIX/bin/python" -c 'import habitat_sim, torch, transformers; print("Habitat-Sim", habitat_sim.__version__, "PyTorch", torch.__version__, "Transformers", transformers.__version__)'
