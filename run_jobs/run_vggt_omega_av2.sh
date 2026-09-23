#!/usr/bin/env bash
# VGGT-Omega AV2 static render on a Ray cluster: generates per-scene configs, then runs ray_run.py.
#   GENERATE_ONLY=1 ./run_jobs/run_vggt_omega_av2.sh      # only write scenarios/07_vggt_omega_av2/configs/
#   ./run_jobs/run_vggt_omega_av2.sh --dry-run             # extra args go to ray_run.py
# Env: SPLITS="train val", CHUSER, CONDA_ENV, NUM_GPUS, MAX_PARALLEL.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

export PYTHONPATH="${PYTHONPATH:-}"
source /workspace/chuser "${CHUSER:-shirokov}"
conda activate "${CONDA_ENV:-/home/jovyan/shares/SR008.nfs2/users/shirokov/conda/envs/vggt_omega}"

cd "${REPO_ROOT}"

SCENARIO="07_vggt_omega_av2"
CONFIGS_DIR="${REPO_ROOT}/scenarios/${SCENARIO}/configs"
SPLITS="${SPLITS:-train val}"

python scripts/generate_av2_scene_configs.py \
  --scenario "${SCENARIO}" \
  --splits ${SPLITS} \
  --output-dir "${CONFIGS_DIR}" \
  ${GENERATE_FORCE:+--force}

if [[ "${GENERATE_ONLY:-0}" == "1" ]]; then
  exit 0
fi

if ! python -c "import ray" >/dev/null 2>&1; then
  python -m pip install -U ray
fi
export PATH="$(python -m site --user-base)/bin:/home/user/.local/bin:/home/jovyan/users/shirokov/.local/bin:${PATH}"

export RAY_DRIVER_DELAY="${RAY_DRIVER_DELAY:-120}"
export RAY_WORKER_DELAY="${RAY_WORKER_DELAY:-30}"

exec "${SCRIPT_DIR}/run_ray_cluster.sh" "${SCENARIO}" \
  --configs-dir "${CONFIGS_DIR}" \
  --ray-address auto \
  --num-gpus "${NUM_GPUS:-1}" \
  --max-parallel "${MAX_PARALLEL:-8}" \
  "$@"
