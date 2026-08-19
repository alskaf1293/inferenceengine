#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
DESIGN_DIR="$REPO_ROOT/physical/experimental/openlane/tiny_network_layers_3_3_3"

export WORK_DIR="${WORK_DIR:-/tmp/ol_tiny_network_layers_3_3_3_wide_layer_macro_boundary_pins}"
export RUN_TAG="${RUN_TAG:-tiny_network_layers_3_3_3_wide_layer_macro_boundary_pins_drt16}"
export PC_LAYER_RUN_DIR="${PC_LAYER_RUN_DIR:-/tmp/ol_pc_layer_k3_n3_m3_wide_targetblock_pinorder_allow_congestion/runs/pc_layer_k3_n3_m3_wide_targetblock_pinorder_allow_congestion_drt16}"
export SYNTHESIZE_BOUNDARY_SIGNAL_PINS="${SYNTHESIZE_BOUNDARY_SIGNAL_PINS:-true}"
export BOUNDARY_PIN_LAYER="${BOUNDARY_PIN_LAYER:-met4}"
export BOUNDARY_PIN_WIDTH="${BOUNDARY_PIN_WIDTH:-1.840}"
export BOUNDARY_PIN_DEPTH="${BOUNDARY_PIN_DEPTH:-1.840}"
export BOUNDARY_PIN_MARGIN="${BOUNDARY_PIN_MARGIN:-20.000}"
export RUN_FILL_INSERTION="${RUN_FILL_INSERTION:-false}"
# Keep the full back_matrix_kn/back_matrix_nk interface. Pruning either matrix
# invalidates this as a full inference-engine fabric hardening probe.

exec "$DESIGN_DIR/scripts/run_wide_layer_macro_channelized.sh"
