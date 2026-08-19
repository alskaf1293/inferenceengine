#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
DESIGN_DIR="$REPO_ROOT/physical/experimental/openlane/tiny_network_2_3_2"

export WORK_DIR="${WORK_DIR:-/tmp/ol_tiny_network_2_3_2_grid_allow_congestion}"
export RUN_TAG="${RUN_TAG:-tiny_network_2_3_2_grid_allow_congestion_drt16}"
export DIE_AREA="${DIE_AREA:-0 0 10400 9200}"
export CORE_AREA="${CORE_AREA:-100 100 10300 9100}"
export RUN_IRDROP_REPORT="${RUN_IRDROP_REPORT:-false}"
export DRT_OPT_ITERS="${DRT_OPT_ITERS:-16}"
export GRT_ALLOW_CONGESTION="${GRT_ALLOW_CONGESTION:-true}"
export GRT_REPAIR_ANTENNAS="${GRT_REPAIR_ANTENNAS:-false}"
export ADD_MET4_EDGE_BAND_BLOCKAGES="${ADD_MET4_EDGE_BAND_BLOCKAGES:-true}"
export MET4_EDGE_BLOCKAGE_WIDTH="${MET4_EDGE_BLOCKAGE_WIDTH:-16.000}"
export MET4_EDGE_BLOCKAGE_BANDS="${MET4_EDGE_BLOCKAGE_BANDS:-900.000:1250.000,2300.000:2550.000}"
export MET4_CUSTOM_BLOCKAGES="${MET4_CUSTOM_BLOCKAGES:-2378.000:1132.000:2395.000:1155.000}"
export MACRO_PLACEMENT_CFG_SRC="${MACRO_PLACEMENT_CFG_SRC:-$DESIGN_DIR/variants/grid/macro_placement.cfg}"

exec "$DESIGN_DIR/scripts/run.sh"
