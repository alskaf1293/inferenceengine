#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
DESIGN_DIR="$REPO_ROOT/physical/experimental/openlane/pc_layer_k3_n3_m3"

export WORK_DIR="${WORK_DIR:-/tmp/ol_pc_layer_k3_n3_m3_wide_targetblock}"
export RUN_TAG="${RUN_TAG:-pc_layer_k3_n3_m3_wide_targetblock_drt16}"
export DIE_AREA="${DIE_AREA:-0 0 10400 3400}"
export CORE_AREA="${CORE_AREA:-100 100 10300 3300}"
export RUN_IRDROP_REPORT="${RUN_IRDROP_REPORT:-false}"
export DRT_OPT_ITERS="${DRT_OPT_ITERS:-16}"
export GRT_REPAIR_ANTENNAS="${GRT_REPAIR_ANTENNAS:-false}"
export ADD_MET4_EDGE_BAND_BLOCKAGES="${ADD_MET4_EDGE_BAND_BLOCKAGES:-true}"
export MET4_EDGE_BLOCKAGE_WIDTH="${MET4_EDGE_BLOCKAGE_WIDTH:-16.000}"
export MET4_EDGE_BLOCKAGE_BANDS="${MET4_EDGE_BLOCKAGE_BANDS:-900.000:1250.000,2300.000:2550.000}"

# Blocks the macro-local channel corresponding to the observed final short at
# top-level (6052.99, 1273.15)-(6053.29, 1273.45) for u_core1 at
# (3666.96, 132.22). Keep the rectangle small so global routing is not starved.
export MET4_CUSTOM_BLOCKAGES="${MET4_CUSTOM_BLOCKAGES:-2378.000:1132.000:2395.000:1155.000}"
export MACRO_PLACEMENT_CFG_SRC="${MACRO_PLACEMENT_CFG_SRC:-$DESIGN_DIR/variants/wide/macro_placement.cfg}"

exec "$DESIGN_DIR/scripts/run.sh"
