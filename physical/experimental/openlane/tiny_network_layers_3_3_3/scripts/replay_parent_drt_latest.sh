#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
IMAGE="${IMAGE:-efabless/openlane:latest}"
RUN_CONFIG="${RUN_CONFIG:-/tmp/ol_tiny_network_layers_3_3_3_mortality_serial32_parent_clean_byte_powerlean_maxmet4/runs/tiny_network_layers_3_3_3_mortality_serial32_parent_clean_byte_powerlean_maxmet4_drt32/config.tcl}"
OUT_PREFIX="${OUT_PREFIX:-/tmp/tiny333_parent_powerlean_maxmet4_latest_minap1}"
OPENLANE_ROOT="${OPENLANE_ROOT:-/home/gregoryv/Documents/mortalcomputer/OpenLane}"
PDK_ROOT="${PDK_ROOT:-/home/gregoryv/.ciel}"
MERGED_LEF="${MERGED_LEF:-/tmp/ol_tiny_network_layers_3_3_3_mortality_serial32_parent_clean_byte_powerlean_maxmet4/runs/tiny_network_layers_3_3_3_mortality_serial32_parent_clean_byte_powerlean_maxmet4_drt32/tmp/merged.nom.lef}"
TOP="${TOP:-tiny_network_layers_3_3_3_mortality_serial32_parent_clean}"
STD_GDS="${STD_GDS:-$PDK_ROOT/sky130A/libs.ref/sky130_fd_sc_hd/gds/sky130_fd_sc_hd.gds}"
L0_GDS="${L0_GDS:-/tmp/ol_pc_layer_k3_n3_m3_mortality_serial32_shim_l0_parent_clean_byte_opt_pinorder/runs/pc_layer_k3_n3_m3_mortality_serial32_shim_l0_parent_clean_byte_opt_pinorder_drt32/results/signoff/pc_layer_k3_n3_m3_mortality_serial32_shim_l0_parent_clean.gds}"
L1_GDS="${L1_GDS:-/tmp/ol_pc_layer_k3_n3_m3_mortality_serial32_shim_l1_parent_clean_byte_opt_pinorder/runs/pc_layer_k3_n3_m3_mortality_serial32_shim_l1_parent_clean_byte_opt_pinorder_drt32/results/signoff/pc_layer_k3_n3_m3_mortality_serial32_shim_l1_parent_clean.gds}"
L2_GDS="${L2_GDS:-/tmp/ol_pc_layer_k3_n3_m3_mortality_serial32_shim_l2_parent_clean_byte_opt_pinorder/runs/pc_layer_k3_n3_m3_mortality_serial32_shim_l2_parent_clean_byte_opt_pinorder_drt32/results/signoff/pc_layer_k3_n3_m3_mortality_serial32_shim_l2_parent_clean.gds}"

DRT_INPUT_ODB="${DRT_INPUT_ODB:-}"
DRT_INPUT_GUIDE="${DRT_INPUT_GUIDE:-}"
if [[ "${DRT_REPAIR_ANTENNAS:-0}" == "1" && "${DRT_REPAIR_REGEN_GUIDES:-0}" == "1" ]]; then
  docker run --rm \
    -v /tmp:/tmp \
    -v "$REPO_ROOT:$REPO_ROOT" \
    -v "$PDK_ROOT:$PDK_ROOT" \
    -v "$OPENLANE_ROOT:/openlane" \
    -e RUN_CONFIG="$RUN_CONFIG" \
    -e OUT_PREFIX="$OUT_PREFIX" \
    -e DRT_ANTENNA_REPAIR_ITERS="${DRT_ANTENNA_REPAIR_ITERS:-}" \
    -e DRT_ANTENNA_RATIO_MARGIN="${DRT_ANTENNA_RATIO_MARGIN:-}" \
    -e DRT_ALLOW_REPAIR_ANTENNA_ERROR="${DRT_ALLOW_REPAIR_ANTENNA_ERROR:-0}" \
    -e DRT_PREINSERT_SINK_DIODES="${DRT_PREINSERT_SINK_DIODES:-0}" \
    "$IMAGE" \
    openroad -exit "$REPO_ROOT/physical/experimental/openlane/tiny_network_layers_3_3_3/scripts/groute_repair_from_run.tcl"
  DRT_INPUT_ODB="$OUT_PREFIX.grt_ant.odb"
  DRT_INPUT_GUIDE="$OUT_PREFIX.grt_ant.guide"
fi

docker run --rm \
  -v /tmp:/tmp \
  -v "$REPO_ROOT:$REPO_ROOT" \
  -v "$PDK_ROOT:$PDK_ROOT" \
  -v "$OPENLANE_ROOT:/openlane" \
  -e RUN_CONFIG="$RUN_CONFIG" \
  -e OUT_PREFIX="$OUT_PREFIX" \
  -e MERGED_LEF="$MERGED_LEF" \
  -e DRT_INPUT_ODB="$DRT_INPUT_ODB" \
  -e DRT_INPUT_GUIDE="$DRT_INPUT_GUIDE" \
  -e DRT_MIN_ACCESS_POINTS=1 \
  -e DRT_REPAIR_ANTENNAS="${DRT_REPAIR_ANTENNAS_DURING_DRT:-0}" \
  -e DRT_ANTENNA_DIODE_CELL="${DRT_ANTENNA_DIODE_CELL:-}" \
  -e DRT_ANTENNA_REPAIR_ITERS="${DRT_ANTENNA_REPAIR_ITERS:-}" \
  -e DRT_ANTENNA_RATIO_MARGIN="${DRT_ANTENNA_RATIO_MARGIN:-}" \
  -e DRT_ALLOW_REPAIR_ANTENNA_ERROR="${DRT_ALLOW_REPAIR_ANTENNA_ERROR:-0}" \
  "$IMAGE" \
  openroad -exit "$REPO_ROOT/physical/experimental/openlane/tiny_network_layers_3_3_3/scripts/droute_no_pin_access_from_run.tcl"

docker run --rm \
  -v /tmp:/tmp \
  -v "$REPO_ROOT:$REPO_ROOT" \
  -v "$PDK_ROOT:$PDK_ROOT" \
  -v "$OPENLANE_ROOT:/openlane" \
  -e INPUT_ODB="$OUT_PREFIX.odb" \
  -e OUTPUT_PREFIX="$OUT_PREFIX" \
  "$IMAGE" \
  openroad -exit "$REPO_ROOT/physical/experimental/openlane/tiny_network_layers_3_3_3/scripts/write_parent_route_artifacts.tcl"

docker run --rm \
  -v /tmp:/tmp \
  -v "$REPO_ROOT:$REPO_ROOT" \
  -v "$PDK_ROOT:$PDK_ROOT" \
  -v "$OPENLANE_ROOT:/openlane" \
  "$IMAGE" \
  klayout -b \
    -rm "$REPO_ROOT/physical/experimental/openlane/tiny_network_layers_3_3_3/scripts/klayout_stream_out_direct.py" \
    -rd output="$OUT_PREFIX.klayout.gds" \
    -rd lyt="$PDK_ROOT/sky130A/libs.tech/klayout/tech/sky130A.lyt" \
    -rd lym="$PDK_ROOT/sky130A/libs.tech/klayout/tech/sky130A.map" \
    -rd lyp="$PDK_ROOT/sky130A/libs.tech/klayout/tech/sky130A.lyp" \
    -rd design_name="$TOP" \
    -rd input_lefs="$MERGED_LEF" \
    -rd input_gds_files="$STD_GDS;$L0_GDS;$L1_GDS;$L2_GDS" \
    -rd seal_gds=NULL \
    -rd clear_cells=0 \
    -rd input="$OUT_PREFIX.def"

ls -lh "$OUT_PREFIX".{odb,def,lef,nl.v,pnl.v,drc,klayout.gds}
