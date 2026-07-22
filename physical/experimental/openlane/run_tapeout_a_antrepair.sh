#!/usr/bin/env bash
set -euo pipefail

ROOT="$(git rev-parse --show-toplevel)"

NEURON_WORK_DIR="${NEURON_WORK_DIR:-/tmp/ol_neuron_core_single_back}"
NEURON_RUN_TAG="${NEURON_RUN_TAG:-n3m3_macro_roomy}"
NEURON_RUN_DIR="${NEURON_RUN_DIR:-$NEURON_WORK_DIR/runs/$NEURON_RUN_TAG}"

PC_LAYER_WORK_DIR="${PC_LAYER_WORK_DIR:-/tmp/ol_pc_layer_k3_n3_m3_tapeout_a_antrepair_blocked}"
PC_LAYER_RUN_TAG="${PC_LAYER_RUN_TAG:-pc_layer_k3_n3_m3_tapeout_a_antrepair_blocked_drt16}"

MET4_CUSTOM_BLOCKAGES="${MET4_CUSTOM_BLOCKAGES:-2378.000:1132.000:2395.000:1155.000,2558.000:1670.000:2572.000:1686.000}"

echo "Tapeout A antenna-repair target: pc_layer_k3_n3_m3"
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
  GRT_REPAIR_ANTENNAS=true \
  MET4_CUSTOM_BLOCKAGES="$MET4_CUSTOM_BLOCKAGES" \
  "$ROOT/physical/experimental/openlane/pc_layer_k3_n3_m3/scripts/run_wide_targetblock_pinorder_allow_congestion.sh"

echo
echo "Tapeout A antenna-repair run complete:"
echo "$PC_LAYER_WORK_DIR/runs/$PC_LAYER_RUN_TAG"
