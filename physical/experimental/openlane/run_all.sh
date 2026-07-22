#!/usr/bin/env bash
set -euo pipefail

ROOT="$(git rev-parse --show-toplevel)"

env \
  WORK_DIR="${NEURON_WORK_DIR:-/tmp/ol_neuron_core_single_back}" \
  RUN_TAG="${NEURON_RUN_TAG:-n3m3_macro_roomy}" \
  "$ROOT/physical/experimental/openlane/neuron_core_single_back_n3m3/scripts/run.sh"

export NEURON_RUN_DIR="${NEURON_RUN_DIR:-/tmp/ol_neuron_core_single_back/runs/n3m3_macro_roomy}"
env \
  WORK_DIR="${PC_LAYER_WORK_DIR:-/tmp/ol_pc_layer_grid_k3}" \
  RUN_TAG="${PC_LAYER_RUN_TAG:-grid_k3_pdn_met4only_check}" \
  NEURON_RUN_DIR="$NEURON_RUN_DIR" \
  "$ROOT/physical/experimental/openlane/pc_layer_grid_k3/scripts/run.sh"
