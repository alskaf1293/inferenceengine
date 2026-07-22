#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
OPENLANE_ROOT="${OPENLANE_ROOT:-/home/gregoryv/Documents/mortalcomputer/OpenLane}"
PDK_ROOT="${PDK_ROOT:-/home/gregoryv/.ciel}"
PDK="${PDK:-sky130A}"
OPENLANE_IMAGE="${OPENLANE_IMAGE:-ghcr.io/the-openroad-project/openlane:ff5509f65b17bfa4068d5336495ab1718987ff69-amd64}"
WORK_DIR="${WORK_DIR:-/tmp/ol_pc_serial32_lane_slice}"
RUN_TAG="${RUN_TAG:-pc_serial32_lane_slice_drt32}"
DESIGN_NAME="${DESIGN_NAME:-pc_serial32_lane_slice}"
TOP_VERILOG="${TOP_VERILOG:-$DESIGN_NAME.v}"
PIN_ORDER_CFG_SRC="${PIN_ORDER_CFG_SRC:-$REPO_ROOT/physical/experimental/openlane/tiny_network_layers_3_3_3/variants/serial32_lane_slice/pin_order.cfg}"

export DESIGN_NAME
export TOP_VERILOG
export PIN_ORDER_CFG_SRC

"$REPO_ROOT/physical/experimental/openlane/tiny_network_layers_3_3_3/scripts/prepare_serial32_lane_slice.sh"

docker run --rm \
  -v /tmp:/tmp \
  -v "$REPO_ROOT:$REPO_ROOT" \
  -v "$PDK_ROOT:$PDK_ROOT" \
  -v "$OPENLANE_ROOT:/openlane" \
  -e PDK_ROOT="$PDK_ROOT" \
  -e PDK="$PDK" \
  -e PWD="$REPO_ROOT" \
  "$OPENLANE_IMAGE" \
  /openlane/flow.tcl -design "$WORK_DIR" -tag "$RUN_TAG" -overwrite
