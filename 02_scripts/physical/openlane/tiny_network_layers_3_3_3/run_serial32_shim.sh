#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
DESIGN_DIR="$REPO_ROOT/physical/experimental/openlane/tiny_network_layers_3_3_3"

SHIM_ROLE="${SHIM_ROLE:-l1}"
case "$SHIM_ROLE" in
  l0|l1|l2) ;;
  *)
    echo "SHIM_ROLE must be l0, l1, or l2" >&2
    exit 2
    ;;
esac

export DESIGN_NAME="${DESIGN_NAME:-pc_layer_k3_n3_m3_mortality_serial32_shim_${SHIM_ROLE}}"
export TOP_VERILOG="${TOP_VERILOG:-pc_layer_k3_n3_m3_mortality_serial32_shim_${SHIM_ROLE}.v}"
export BLACKBOX_VERILOG="${BLACKBOX_VERILOG:-pc_layer_k3_n3_m3_mortality_serial32_wrapper_blackbox.v}"
export PC_LAYER_MACRO_NAME="${PC_LAYER_MACRO_NAME:-pc_layer_k3_n3_m3_mortality_serial32_wrapper}"
export PC_LAYER_RUN_DIR="${PC_LAYER_RUN_DIR:-/tmp/ol_pc_layer_k3_n3_m3_mortality_serial32_wrapper_pinordered_x180_gds_drt32/runs/pc_layer_k3_n3_m3_mortality_serial32_wrapper_pinordered_x180_gds_drt32}"
export PC_LAYER_LEF_OVERRIDE="${PC_LAYER_LEF_OVERRIDE:-$PC_LAYER_RUN_DIR/results/signoff/$PC_LAYER_MACRO_NAME.lef}"
export PC_LAYER_LEF_IS_PARENT="${PC_LAYER_LEF_IS_PARENT:-true}"
export PC_LAYER_GDS="${PC_LAYER_GDS:-$PC_LAYER_RUN_DIR/results/signoff/$PC_LAYER_MACRO_NAME.gds}"
export PC_LAYER_LIB="${PC_LAYER_LIB:-$PC_LAYER_RUN_DIR/results/signoff/$PC_LAYER_MACRO_NAME.lib}"
export EXTRA_LEFS="${EXTRA_LEFS:-[\"$PC_LAYER_LEF_OVERRIDE\"]}"
export OMIT_EXTRA_GDS="${OMIT_EXTRA_GDS:-true}"
export MACRO_PLACEMENT_CFG_SRC="${MACRO_PLACEMENT_CFG_SRC:-$DESIGN_DIR/variants/shim_serial32/macro_placement.cfg}"
export PIN_ORDER_CFG_SRC="${PIN_ORDER_CFG_SRC:-$DESIGN_DIR/variants/shim_serial32/pin_order_${SHIM_ROLE}.cfg}"
export WORK_DIR="${WORK_DIR:-/tmp/ol_pc_layer_k3_n3_m3_mortality_serial32_shim_${SHIM_ROLE}}"
export RUN_TAG="${RUN_TAG:-pc_layer_k3_n3_m3_mortality_serial32_shim_${SHIM_ROLE}_drt32}"
export DIE_AREA="${DIE_AREA:-0 0 11600 4600}"
export CORE_AREA="${CORE_AREA:-50 50 11550 4550}"
export DRT_OPT_ITERS="${DRT_OPT_ITERS:-32}"
export PL_RESIZER_DESIGN_OPTIMIZATIONS="${PL_RESIZER_DESIGN_OPTIMIZATIONS:-0}"
export PL_RESIZER_TIMING_OPTIMIZATIONS="${PL_RESIZER_TIMING_OPTIMIZATIONS:-0}"
export GLB_RESIZER_DESIGN_OPTIMIZATIONS="${GLB_RESIZER_DESIGN_OPTIMIZATIONS:-0}"
export GLB_RESIZER_TIMING_OPTIMIZATIONS="${GLB_RESIZER_TIMING_OPTIMIZATIONS:-0}"
export RUN_TAP_DECAP_INSERTION="${RUN_TAP_DECAP_INSERTION:-false}"
export RUN_PDN="${RUN_PDN:-false}"
export FP_PDN_CORE_RING="${FP_PDN_CORE_RING:-0}"
export FP_PDN_ENABLE_MACROS_GRID="${FP_PDN_ENABLE_MACROS_GRID:-0}"
export FP_PDN_ENABLE_RAILS="${FP_PDN_ENABLE_RAILS:-0}"
export FP_PDN_CHECK_NODES="${FP_PDN_CHECK_NODES:-0}"
export RUN_FILL_INSERTION="${RUN_FILL_INSERTION:-false}"

exec "$DESIGN_DIR/scripts/run_wide_layer_macro_mortality.sh"
