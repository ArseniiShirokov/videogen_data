#!/usr/bin/env bash
# VGGT-Omega AV2 multi-camera val split only (wrapper around run_vggt_omega_av2_multicam.sh).
exec env SPLITS=val "$(dirname "$0")/run_vggt_omega_av2_multicam.sh" "$@"
