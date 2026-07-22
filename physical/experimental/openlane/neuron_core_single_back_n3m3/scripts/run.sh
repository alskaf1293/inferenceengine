#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
OPENLANE_ROOT="${OPENLANE_ROOT:-/home/gregoryv/Documents/mortalcomputer/OpenLane}"
PDK_ROOT="${PDK_ROOT:-/home/gregoryv/.ciel}"
PDK="${PDK:-sky130A}"
OPENLANE_IMAGE="${OPENLANE_IMAGE:-ghcr.io/the-openroad-project/openlane:ff5509f65b17bfa4068d5336495ab1718987ff69-amd64}"
WORK_DIR="${WORK_DIR:-/tmp/ol_neuron_core_single_back}"
RUN_TAG="${RUN_TAG:-n3m3_macro_roomy}"
DESIGN_NAME="${DESIGN_NAME:-neuron_core_single_back_n3m3}"
WRAPPER_FILE="${WRAPPER_FILE:-neuron_core_single_back_n3m3_wrapper.v}"

DESIGN_NAME="$DESIGN_NAME" WRAPPER_FILE="$WRAPPER_FILE" \
  "$REPO_ROOT/physical/experimental/openlane/neuron_core_single_back_n3m3/scripts/prepare.sh"

docker run --rm \
  -v /tmp:/tmp \
  -v "$REPO_ROOT:$REPO_ROOT" \
  -v "$PDK_ROOT:$PDK_ROOT" \
  -v "$OPENLANE_ROOT:/openlane" \
  -e PDK_ROOT="$PDK_ROOT" \
  -e PDK="$PDK" \
  "$OPENLANE_IMAGE" \
  /openlane/flow.tcl -design "$WORK_DIR" -tag "$RUN_TAG" -overwrite
