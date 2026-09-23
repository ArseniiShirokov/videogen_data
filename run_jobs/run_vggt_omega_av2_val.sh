#!/usr/bin/env bash
# VGGT-Omega AV2 val split only (wrapper around run_vggt_omega_av2.sh).
exec env SPLITS=val "$(dirname "$0")/run_vggt_omega_av2.sh" "$@"
