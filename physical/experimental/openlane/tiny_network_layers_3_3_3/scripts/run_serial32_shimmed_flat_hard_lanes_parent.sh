#!/usr/bin/env bash
set -euo pipefail

export WORK_DIR="${WORK_DIR:-/tmp/ol_tiny_network_layers_3_3_3_mortality_serial32_shimmed_flat_hard_lanes_parent}"
export RUN_TAG="${RUN_TAG:-tiny_network_layers_3_3_3_mortality_serial32_shimmed_flat_hard_lanes_parent_drt32}"
export LANE_SLICE_RUN_DIR="${LANE_SLICE_RUN_DIR:-/tmp/ol_pc_serial32_lane_slice_flat/runs/pc_serial32_lane_slice_flat_3000x500_drt32}"

exec "$(git rev-parse --show-toplevel)/physical/experimental/openlane/tiny_network_layers_3_3_3/scripts/run_serial32_shimmed_hard_lanes_parent.sh"
