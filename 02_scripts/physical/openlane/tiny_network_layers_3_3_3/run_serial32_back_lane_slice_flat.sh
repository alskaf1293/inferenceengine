#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
DESIGN_DIR="$REPO_ROOT/physical/experimental/openlane/tiny_network_layers_3_3_3"

export DESIGN_NAME="${DESIGN_NAME:-pc_serial32_back_lane_slice}"
export TOP_VERILOG="${TOP_VERILOG:-pc_serial32_back_lane_slice.v}"
export PIN_ORDER_CFG_SRC="${PIN_ORDER_CFG_SRC:-$DESIGN_DIR/variants/serial32_back_lane_slice/pin_order.cfg}"
export WORK_DIR="${WORK_DIR:-/tmp/ol_pc_serial32_back_lane_slice_flat}"
export RUN_TAG="${RUN_TAG:-pc_serial32_back_lane_slice_flat_2400x420_drt32}"
export DIE_AREA="${DIE_AREA:-0 0 2400 420}"
export CORE_AREA="${CORE_AREA:-50 50 2350 370}"
export FP_CORE_UTIL="${FP_CORE_UTIL:-20}"
export PL_TARGET_DENSITY="${PL_TARGET_DENSITY:-0.25}"

exec "$DESIGN_DIR/scripts/run_serial32_lane_slice.sh"
