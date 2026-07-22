#!/usr/bin/env bash
set -euo pipefail

ROOT="$(git rev-parse --show-toplevel)"

NEURON_WORK_DIR="${NEURON_WORK_DIR:-/tmp/ol_neuron_core_single_back}"
NEURON_RUN_TAG="${NEURON_RUN_TAG:-n3m3_macro_roomy}"
NEURON_RUN_DIR="${NEURON_RUN_DIR:-$NEURON_WORK_DIR/runs/$NEURON_RUN_TAG}"

PC_LAYER_WORK_DIR="${PC_LAYER_WORK_DIR:-/tmp/ol_pc_layer_k3_n3_m3_wide_targetblock_pinorder_allow_congestion}"
PC_LAYER_RUN_TAG="${PC_LAYER_RUN_TAG:-pc_layer_k3_n3_m3_wide_targetblock_pinorder_allow_congestion_drt16}"

echo "Tapeout A target: pc_layer_k3_n3_m3"
echo "Full back_matrix_kn_flat/back_matrix_nk_flat interface must remain present."
echo

"$ROOT/physical/experimental/openlane/check_tapeout_a_contract.sh"
echo

env \
  WORK_DIR="$NEURON_WORK_DIR" \
  RUN_TAG="$NEURON_RUN_TAG" \
  "$ROOT/physical/experimental/openlane/neuron_core_single_back_n3m3/scripts/run.sh"

env \
  WORK_DIR="$PC_LAYER_WORK_DIR" \
  RUN_TAG="$PC_LAYER_RUN_TAG" \
  NEURON_RUN_DIR="$NEURON_RUN_DIR" \
  "$ROOT/physical/experimental/openlane/pc_layer_k3_n3_m3/scripts/run_wide_targetblock_pinorder_allow_congestion.sh"

echo
echo "Tapeout A run complete:"
echo "$PC_LAYER_WORK_DIR/runs/$PC_LAYER_RUN_TAG"
