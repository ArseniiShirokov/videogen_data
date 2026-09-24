#!/usr/bin/env bash
# VGGT-Omega AV2 multi-camera static render on this machine (no Ray, no cloud job):
# scenes are downloaded from rclone remote "avteam", several workers per GPU, resumable.
#   ./run_jobs/run_vggt_omega_av2_multicam_local.sh val --limit 5
#   ./run_jobs/run_vggt_omega_av2_multicam_local.sh train val
#   ./run_jobs/run_vggt_omega_av2_multicam_local.sh val --scenes <uuid> --frame-end 30
# All args go to scripts/run_multicam_local.py (--help for the full list). Env: CHUSER, CONDA_ENV.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

source /home/jovyan/chuser "${CHUSER:-glazkov}"
conda activate "${CONDA_ENV:-vggt_omega}"

set -euo pipefail
cd "${REPO_ROOT}"
exec python scripts/run_multicam_local.py "$@"
