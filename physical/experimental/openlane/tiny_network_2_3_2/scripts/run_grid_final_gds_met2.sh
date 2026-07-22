#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
DESIGN_DIR="$REPO_ROOT/physical/experimental/openlane/tiny_network_2_3_2"

export WORK_DIR="${WORK_DIR:-/tmp/ol_tiny_network_2_3_2_grid_final_gds_met2}"
export RUN_TAG="${RUN_TAG:-tiny_network_2_3_2_grid_final_gds_met2_drt32}"
export DIE_AREA="${DIE_AREA:-0 0 10400 9200}"
export CORE_AREA="${CORE_AREA:-100 100 10300 9100}"
export RUN_IRDROP_REPORT="${RUN_IRDROP_REPORT:-false}"
export DRT_OPT_ITERS="${DRT_OPT_ITERS:-32}"
export ROUTING_CORES="${ROUTING_CORES:-8}"
export RT_MIN_LAYER="${RT_MIN_LAYER:-met2}"
export DRT_MIN_LAYER="${DRT_MIN_LAYER:-met2}"
export RT_MAX_LAYER="${RT_MAX_LAYER:-met5}"
export GRT_ALLOW_CONGESTION="${GRT_ALLOW_CONGESTION:-true}"
export GRT_REPAIR_ANTENNAS="${GRT_REPAIR_ANTENNAS:-false}"
export COLLAPSE_OBS_FOR_PARENT="${COLLAPSE_OBS_FOR_PARENT:-true}"
export OBS_COLLAPSE_INSET="${OBS_COLLAPSE_INSET:-8.000}"
export OBS_COLLAPSE_LAYERS="${OBS_COLLAPSE_LAYERS:-li1,mcon,met1,via,met2,via2,met3,via3}"
export OBS_PRESERVE_LAYERS="${OBS_PRESERVE_LAYERS:-met4}"
export ADD_MET4_EDGE_BAND_BLOCKAGES="${ADD_MET4_EDGE_BAND_BLOCKAGES:-true}"
export MET4_EDGE_BLOCKAGE_WIDTH="${MET4_EDGE_BLOCKAGE_WIDTH:-16.000}"
export MET4_EDGE_BLOCKAGE_BANDS="${MET4_EDGE_BLOCKAGE_BANDS:-900.000:1250.000,2300.000:2550.000}"
export MET4_CUSTOM_BLOCKAGES="${MET4_CUSTOM_BLOCKAGES:-2378.000:1132.000:2395.000:1155.000}"
export MACRO_PLACEMENT_CFG_SRC="${MACRO_PLACEMENT_CFG_SRC:-$DESIGN_DIR/variants/grid/macro_placement.cfg}"

exec "$DESIGN_DIR/scripts/run.sh"
