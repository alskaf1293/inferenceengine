#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
DESIGN_DIR="$REPO_ROOT/physical/experimental/openlane/pc_layer_grid_k3"

export WORK_DIR="${WORK_DIR:-/tmp/ol_pc_layer_grid_k3_wide_edge16}"
export RUN_TAG="${RUN_TAG:-grid_k3_wide_edge16_drt16}"
export DIE_AREA="${DIE_AREA:-0 0 10400 3400}"
export CORE_AREA="${CORE_AREA:-100 100 10300 3300}"
export RUN_IRDROP_REPORT="${RUN_IRDROP_REPORT:-false}"
export DRT_OPT_ITERS="${DRT_OPT_ITERS:-16}"
export ADD_MET4_EDGE_BLOCKAGE="${ADD_MET4_EDGE_BLOCKAGE:-true}"
export MET4_EDGE_BLOCKAGE_WIDTH="${MET4_EDGE_BLOCKAGE_WIDTH:-16.000}"
export MACRO_PLACEMENT_CFG_SRC="${MACRO_PLACEMENT_CFG_SRC:-$DESIGN_DIR/variants/wide/macro_placement.cfg}"

exec "$DESIGN_DIR/scripts/run.sh"
