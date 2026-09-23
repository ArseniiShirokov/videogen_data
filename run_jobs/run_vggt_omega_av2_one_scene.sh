#!/usr/bin/env bash
# Run one VGGT-Omega AV2 scene without Ray:
#   ./run_jobs/run_vggt_omega_av2_one_scene.sh val <scene_uuid> [--steps download render save_pairs]
# Env: CHUSER, CONDA_ENV, KEEP_CONFIG=1 (keep the temp job YAML).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

export PYTHONPATH="${PYTHONPATH:-}"
source /workspace/chuser "${CHUSER:-shirokov}"
conda activate "${CONDA_ENV:-/home/jovyan/shares/SR008.nfs2/users/shirokov/conda/envs/vggt_omega}"

cd "${REPO_ROOT}"

if [[ $# -gt 0 && "${1}" != --* ]]; then
  SPLIT="${1}"
  shift
else
  SPLIT="${SPLIT:-val}"
fi

if [[ $# -gt 0 && "${1}" != --* ]]; then
  SCENE="${1}"
  shift
fi

if [[ -z "${SCENE:-}" ]]; then
  echo "Usage: $0 train|val <scene_uuid> [run.py args, e.g. --steps ...]" >&2
  echo "Or set SPLIT=val SCENE=<scene_uuid> in the environment." >&2
  exit 2
fi

if [[ "${SPLIT}" != "train" && "${SPLIT}" != "val" ]]; then
  echo "ERROR: SPLIT must be 'train' or 'val', got '${SPLIT}'" >&2
  exit 2
fi

SCENE_SAFE="${SCENE//[^A-Za-z0-9_]/_}"
CONFIG_ID="single_${SPLIT}_${SCENE_SAFE}"
CONFIG_FILE="$(mktemp "/tmp/vggt_omega_av2_${CONFIG_ID}.XXXXXX.yaml")"

cat > "${CONFIG_FILE}" <<EOF
config_id: "${CONFIG_ID}"
download:
  split: "${SPLIT}"
  scene: "${SCENE}"
EOF

remove_temp_config() {
  if [[ "${KEEP_CONFIG:-0}" != "1" ]]; then
    rm -f "${CONFIG_FILE}"
  else
    echo "Kept config: ${CONFIG_FILE}"
  fi
}
trap remove_temp_config EXIT

echo "Scenario : 07_vggt_omega_av2"
echo "Split    : ${SPLIT}"
echo "Scene    : ${SCENE}"
echo "Config   : ${CONFIG_FILE}"
echo

if [[ $# -eq 0 ]]; then
  set -- --steps download render save_pairs cleanup
fi

python run.py 07_vggt_omega_av2 --config "${CONFIG_FILE}" "$@"
