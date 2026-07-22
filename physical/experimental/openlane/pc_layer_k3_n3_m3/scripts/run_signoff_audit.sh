#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
OPENLANE_ROOT="${OPENLANE_ROOT:-/home/gregoryv/Documents/mortalcomputer/OpenLane}"
PDK_ROOT="${PDK_ROOT:-/home/gregoryv/.ciel}"
PDK="${PDK:-sky130A}"
OPENLANE_IMAGE="${OPENLANE_IMAGE:-ghcr.io/the-openroad-project/openlane:ff5509f65b17bfa4068d5336495ab1718987ff69-amd64}"
PC_LAYER_RUN_DIR="${PC_LAYER_RUN_DIR:-/tmp/ol_pc_layer_k3_n3_m3_wide_targetblock_pinorder_allow_congestion/runs/pc_layer_k3_n3_m3_wide_targetblock_pinorder_allow_congestion_drt16}"
SIGNOFF_AUDIT_MODE="${SIGNOFF_AUDIT_MODE:-antenna}"

case "$SIGNOFF_AUDIT_MODE" in
  antenna|magic_drc_def|magic_drc_gds|summary) ;;
  *)
    echo "SIGNOFF_AUDIT_MODE must be one of: antenna, magic_drc_def, magic_drc_gds, summary" >&2
    exit 2
    ;;
esac

docker run --rm \
  -v /tmp:/tmp \
  -v "$REPO_ROOT:$REPO_ROOT" \
  -v "$PDK_ROOT:$PDK_ROOT" \
  -v "$OPENLANE_ROOT:/openlane" \
  -e PDK_ROOT="$PDK_ROOT" \
  -e PDK="$PDK" \
  -e PC_LAYER_RUN_DIR="$PC_LAYER_RUN_DIR" \
  -e SIGNOFF_AUDIT_MODE="$SIGNOFF_AUDIT_MODE" \
  "$OPENLANE_IMAGE" \
  /openlane/flow.tcl -interactive -file "$REPO_ROOT/physical/experimental/openlane/pc_layer_k3_n3_m3/scripts/signoff_audit.tcl"
