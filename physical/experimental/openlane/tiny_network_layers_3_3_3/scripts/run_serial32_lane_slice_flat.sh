#!/usr/bin/env bash
set -euo pipefail

export WORK_DIR="${WORK_DIR:-/tmp/ol_pc_serial32_lane_slice_flat}"
export RUN_TAG="${RUN_TAG:-pc_serial32_lane_slice_flat_3000x500_drt32}"
export DIE_AREA="${DIE_AREA:-0 0 3000 500}"
export CORE_AREA="${CORE_AREA:-50 50 2950 450}"
export FP_CORE_UTIL="${FP_CORE_UTIL:-20}"
export PL_TARGET_DENSITY="${PL_TARGET_DENSITY:-0.25}"

exec "$(git rev-parse --show-toplevel)/physical/experimental/openlane/tiny_network_layers_3_3_3/scripts/run_serial32_lane_slice.sh"
