#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
DESIGN_DIR="$REPO_ROOT/physical/experimental/openlane/pc_layer_grid_k3"

export WORK_DIR="${WORK_DIR:-/tmp/ol_pc_layer_grid_k3_wide_shift4p6}"
export RUN_TAG="${RUN_TAG:-grid_k3_wide_shift4p6_drt16}"
export DIE_AREA="${DIE_AREA:-0 0 10400 3400}"
export CORE_AREA="${CORE_AREA:-100 100 10300 3300}"
export RUN_IRDROP_REPORT="${RUN_IRDROP_REPORT:-false}"
export DRT_OPT_ITERS="${DRT_OPT_ITERS:-16}"
export MACRO_PLACEMENT_CFG_SRC="${MACRO_PLACEMENT_CFG_SRC:-$DESIGN_DIR/variants/wide_shift4p6/macro_placement.cfg}"

exec "$DESIGN_DIR/scripts/run.sh"
