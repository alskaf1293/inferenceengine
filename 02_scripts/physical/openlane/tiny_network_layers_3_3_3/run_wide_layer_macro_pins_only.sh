#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
DESIGN_DIR="$REPO_ROOT/physical/experimental/openlane/tiny_network_layers_3_3_3"

export WORK_DIR="${WORK_DIR:-/tmp/ol_tiny_network_layers_3_3_3_wide_layer_macro_pins_only}"
export RUN_TAG="${RUN_TAG:-tiny_network_layers_3_3_3_wide_layer_macro_pins_only_drt16}"
export DIE_AREA="${DIE_AREA:-0 0 39000 4400}"
export CORE_AREA="${CORE_AREA:-100 100 38900 4300}"
export RUN_IRDROP_REPORT="${RUN_IRDROP_REPORT:-false}"
export DRT_OPT_ITERS="${DRT_OPT_ITERS:-16}"
export ROUTING_CORES="${ROUTING_CORES:-8}"
export GRT_ALLOW_CONGESTION="${GRT_ALLOW_CONGESTION:-true}"
export GRT_REPAIR_ANTENNAS="${GRT_REPAIR_ANTENNAS:-false}"
export COLLAPSE_OBS_FOR_PARENT="${COLLAPSE_OBS_FOR_PARENT:-true}"
export OBS_COLLAPSE_INSET="${OBS_COLLAPSE_INSET:-8.000}"
export OBS_COLLAPSE_LAYERS="${OBS_COLLAPSE_LAYERS:-li1,mcon,met1,via,met2,via2,met3,via3,met4,via4,met5}"
export OBS_PRESERVE_LAYERS="${OBS_PRESERVE_LAYERS-}"
export MACRO_PLACEMENT_CFG_SRC="${MACRO_PLACEMENT_CFG_SRC:-$DESIGN_DIR/variants/wide/macro_placement.cfg}"

exec "$DESIGN_DIR/scripts/run.sh"
