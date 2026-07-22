#!/usr/bin/env bash
set -euo pipefail

ROOT="$(git rev-parse --show-toplevel)"

NEURON_WORK_DIR="${NEURON_WORK_DIR:-/tmp/ol_neuron_core_single_back}"
NEURON_RUN_TAG="${NEURON_RUN_TAG:-n3m3_macro_roomy}"
NEURON_RUN_DIR="${NEURON_RUN_DIR:-$NEURON_WORK_DIR/runs/$NEURON_RUN_TAG}"

PC_LAYER_WORK_DIR="${PC_LAYER_WORK_DIR:-/tmp/ol_pc_layer_k3_n3_m3_wide_targetblock_pinorder_allow_congestion}"
PC_LAYER_RUN_TAG="${PC_LAYER_RUN_TAG:-pc_layer_k3_n3_m3_wide_targetblock_pinorder_allow_congestion_drt16}"
PC_LAYER_RUN_DIR="${PC_LAYER_RUN_DIR:-$PC_LAYER_WORK_DIR/runs/$PC_LAYER_RUN_TAG}"

NETWORK_WORK_DIR="${NETWORK_WORK_DIR:-/tmp/ol_tiny_network_layers_3_3_3_wide_layer_macro_channelized_pinordered}"
NETWORK_RUN_TAG="${NETWORK_RUN_TAG:-tiny_network_layers_3_3_3_wide_layer_macro_channelized_pinordered_drt16}"

env \
  WORK_DIR="$NEURON_WORK_DIR" \
  RUN_TAG="$NEURON_RUN_TAG" \
  "$ROOT/physical/experimental/openlane/neuron_core_single_back_n3m3/scripts/run.sh"

env \
  WORK_DIR="$PC_LAYER_WORK_DIR" \
  RUN_TAG="$PC_LAYER_RUN_TAG" \
  NEURON_RUN_DIR="$NEURON_RUN_DIR" \
  "$ROOT/physical/experimental/openlane/pc_layer_k3_n3_m3/scripts/run_wide_targetblock_pinorder_allow_congestion.sh"

env \
  WORK_DIR="$NETWORK_WORK_DIR" \
  RUN_TAG="$NETWORK_RUN_TAG" \
  PC_LAYER_RUN_DIR="$PC_LAYER_RUN_DIR" \
  "$ROOT/physical/experimental/openlane/tiny_network_layers_3_3_3/scripts/run_wide_layer_macro_channelized_pinordered.sh"
