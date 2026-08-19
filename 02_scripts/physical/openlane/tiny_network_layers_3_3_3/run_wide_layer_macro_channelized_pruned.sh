#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
DESIGN_DIR="$REPO_ROOT/physical/experimental/openlane/tiny_network_layers_3_3_3"

export WORK_DIR="${WORK_DIR:-/tmp/ol_tiny_network_layers_3_3_3_wide_layer_macro_channelized_pruned}"
export RUN_TAG="${RUN_TAG:-tiny_network_layers_3_3_3_wide_layer_macro_channelized_pruned_drt16}"
export DIE_AREA="${DIE_AREA:-0 0 39000 4400}"
export CORE_AREA="${CORE_AREA:-100 100 38900 4300}"
export RUN_IRDROP_REPORT="${RUN_IRDROP_REPORT:-false}"
export DRT_OPT_ITERS="${DRT_OPT_ITERS:-16}"
export ROUTING_CORES="${ROUTING_CORES:-8}"
export GRT_ALLOW_CONGESTION="${GRT_ALLOW_CONGESTION:-true}"
export GRT_OVERFLOW_ITERS="${GRT_OVERFLOW_ITERS:-20}"
export GRT_REPAIR_ANTENNAS="${GRT_REPAIR_ANTENNAS:-false}"
export GLB_RESIZER_DESIGN_OPTIMIZATIONS="${GLB_RESIZER_DESIGN_OPTIMIZATIONS:-0}"
export GLB_RESIZER_TIMING_OPTIMIZATIONS="${GLB_RESIZER_TIMING_OPTIMIZATIONS:-0}"
export COLLAPSE_OBS_FOR_PARENT="${COLLAPSE_OBS_FOR_PARENT:-true}"
export OBS_COLLAPSE_INSET="${OBS_COLLAPSE_INSET:-8.000}"
export OBS_COLLAPSE_LAYERS="${OBS_COLLAPSE_LAYERS:-li1,mcon,met1,via,met2,via2,met3,via3}"
export OBS_CHANNEL_LAYERS="${OBS_CHANNEL_LAYERS:-met1,via,met2,via2,met3,via3}"
export OBS_HORIZONTAL_CHANNELS="${OBS_HORIZONTAL_CHANNELS:-350.000:650.000,1500.000:1900.000,2750.000:3050.000}"
export OBS_PRESERVE_LAYERS="${OBS_PRESERVE_LAYERS-}"
export REMOVE_PINS_REGEX="${REMOVE_PINS_REGEX:-back_matrix_nk_flat\\[[0-9]+\\]}"
export MACRO_PLACEMENT_CFG_SRC="${MACRO_PLACEMENT_CFG_SRC:-$DESIGN_DIR/variants/wide/macro_placement.cfg}"

exec "$DESIGN_DIR/scripts/run.sh"
