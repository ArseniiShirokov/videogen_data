#!/usr/bin/env bash
# VGGT-Omega AV2 multi-camera train split only (wrapper around run_vggt_omega_av2_multicam.sh).
exec env SPLITS=train "$(dirname "$0")/run_vggt_omega_av2_multicam.sh" "$@"
