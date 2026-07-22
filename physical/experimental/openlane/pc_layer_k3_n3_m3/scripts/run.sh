#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
OPENLANE_ROOT="${OPENLANE_ROOT:-/home/gregoryv/Documents/mortalcomputer/OpenLane}"
PDK_ROOT="${PDK_ROOT:-/home/gregoryv/.ciel}"
PDK="${PDK:-sky130A}"
OPENLANE_IMAGE="${OPENLANE_IMAGE:-ghcr.io/the-openroad-project/openlane:ff5509f65b17bfa4068d5336495ab1718987ff69-amd64}"
WORK_DIR="${WORK_DIR:-/tmp/ol_pc_layer_k3_n3_m3}"
RUN_TAG="${RUN_TAG:-pc_layer_k3_n3_m3_probe}"
DESIGN_NAME="${DESIGN_NAME:-pc_layer_k3_n3_m3}"
LAYER_SRC_FILE="${LAYER_SRC_FILE:-pc_layer_k3_n3_m3.v}"
NEURON_BLACKBOX_FILE="${NEURON_BLACKBOX_FILE:-neuron_core_single_back_n3m3_blackbox.v}"
NEURON_MACRO_NAME="${NEURON_MACRO_NAME:-neuron_core_single_back_n3m3}"

DESIGN_NAME="$DESIGN_NAME" \
LAYER_SRC_FILE="$LAYER_SRC_FILE" \
NEURON_BLACKBOX_FILE="$NEURON_BLACKBOX_FILE" \
NEURON_MACRO_NAME="$NEURON_MACRO_NAME" \
  "$REPO_ROOT/physical/experimental/openlane/pc_layer_k3_n3_m3/scripts/prepare.sh"

docker run --rm \
  -v /tmp:/tmp \
  -v "$REPO_ROOT:$REPO_ROOT" \
  -v "$PDK_ROOT:$PDK_ROOT" \
  -v "$OPENLANE_ROOT:/openlane" \
  -e PDK_ROOT="$PDK_ROOT" \
  -e PDK="$PDK" \
  -e PWD="$REPO_ROOT" \
  -e DESIGN_NAME="$DESIGN_NAME" \
  -e LAYER_SRC_FILE="$LAYER_SRC_FILE" \
  -e NEURON_BLACKBOX_FILE="$NEURON_BLACKBOX_FILE" \
  -e NEURON_MACRO_NAME="$NEURON_MACRO_NAME" \
  "$OPENLANE_IMAGE" \
  /openlane/flow.tcl -design "$WORK_DIR" -tag "$RUN_TAG" -overwrite
