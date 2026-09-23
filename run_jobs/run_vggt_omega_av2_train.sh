#!/usr/bin/env bash
# VGGT-Omega AV2 train split only (wrapper around run_vggt_omega_av2.sh).
exec env SPLITS=train "$(dirname "$0")/run_vggt_omega_av2.sh" "$@"
