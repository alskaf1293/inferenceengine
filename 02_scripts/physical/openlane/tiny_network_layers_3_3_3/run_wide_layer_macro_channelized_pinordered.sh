#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
DESIGN_DIR="$REPO_ROOT/physical/experimental/openlane/tiny_network_layers_3_3_3"

export WORK_DIR="${WORK_DIR:-/tmp/ol_tiny_network_layers_3_3_3_wide_layer_macro_channelized_pinordered}"
export RUN_TAG="${RUN_TAG:-tiny_network_layers_3_3_3_wide_layer_macro_channelized_pinordered_drt16}"
export PC_LAYER_RUN_DIR="${PC_LAYER_RUN_DIR:-/tmp/ol_pc_layer_k3_n3_m3_wide_targetblock_pinorder_allow_congestion/runs/pc_layer_k3_n3_m3_wide_targetblock_pinorder_allow_congestion_drt16}"

exec "$DESIGN_DIR/scripts/run_wide_layer_macro_channelized.sh"
