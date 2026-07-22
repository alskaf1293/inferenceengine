#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
DESIGN_DIR="$REPO_ROOT/physical/experimental/openlane/tiny_network_layers_3_3_3"

ROUTE_LEF_DIR="${ROUTE_LEF_DIR:-/tmp/pc_serial32_shim_route_lefs}"
OUT_DIR="$ROUTE_LEF_DIR" "$DESIGN_DIR/scripts/make_route_facing_shim_lefs.sh"

SHIM_L0_RUN_DIR="${SHIM_L0_RUN_DIR:-/tmp/ol_pc_layer_k3_n3_m3_mortality_serial32_shim_l0_drt32_gds/runs/pc_layer_k3_n3_m3_mortality_serial32_shim_l0_drt32_gds}"
SHIM_L1_RUN_DIR="${SHIM_L1_RUN_DIR:-/tmp/ol_pc_layer_k3_n3_m3_mortality_serial32_shim_l1_drt32_gds/runs/pc_layer_k3_n3_m3_mortality_serial32_shim_l1_drt32_gds}"
SHIM_L2_RUN_DIR="${SHIM_L2_RUN_DIR:-/tmp/ol_pc_layer_k3_n3_m3_mortality_serial32_shim_l2_drt32_gds/runs/pc_layer_k3_n3_m3_mortality_serial32_shim_l2_drt32_gds}"
LANE_SLICE_RUN_DIR="${LANE_SLICE_RUN_DIR:-/tmp/ol_pc_serial32_lane_slice_flat/runs/pc_serial32_lane_slice_flat_3000x500_drt32}"

SHIM_L0="pc_layer_k3_n3_m3_mortality_serial32_shim_l0"
SHIM_L1="pc_layer_k3_n3_m3_mortality_serial32_shim_l1"
SHIM_L2="pc_layer_k3_n3_m3_mortality_serial32_shim_l2"
LANE="pc_serial32_lane_slice"

export WORK_DIR="${WORK_DIR:-/tmp/ol_tiny_network_layers_3_3_3_mortality_serial32_shimmed_flat_hard_lanes_route_lefs_parent}"
export RUN_TAG="${RUN_TAG:-tiny_network_layers_3_3_3_mortality_serial32_shimmed_flat_hard_lanes_route_lefs_parent_drt32}"
export LANE_SLICE_RUN_DIR
export PC_LAYER_LEF_OVERRIDE="$ROUTE_LEF_DIR/$SHIM_L0.lef"
export EXTRA_LEFS="[\"$ROUTE_LEF_DIR/$SHIM_L0.lef\",\"$ROUTE_LEF_DIR/$SHIM_L1.lef\",\"$ROUTE_LEF_DIR/$SHIM_L2.lef\",\"$LANE_SLICE_RUN_DIR/results/signoff/$LANE.lef\"]"
export EXTRA_GDS_FILES="[\"$SHIM_L0_RUN_DIR/results/signoff/$SHIM_L0.gds\",\"$SHIM_L1_RUN_DIR/results/signoff/$SHIM_L1.gds\",\"$SHIM_L2_RUN_DIR/results/signoff/$SHIM_L2.gds\",\"$LANE_SLICE_RUN_DIR/results/signoff/$LANE.gds\"]"
export EXTRA_LIBS="[\"$SHIM_L0_RUN_DIR/results/signoff/$SHIM_L0.lib\",\"$SHIM_L1_RUN_DIR/results/signoff/$SHIM_L1.lib\",\"$SHIM_L2_RUN_DIR/results/signoff/$SHIM_L2.lib\",\"$LANE_SLICE_RUN_DIR/results/signoff/$LANE.lib\"]"

exec "$DESIGN_DIR/scripts/run_serial32_shimmed_hard_lanes_parent.sh"
