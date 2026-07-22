#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
WORK_DIR="${WORK_DIR:-/tmp/ol_tiny_network_layers_3_3_3}"
PC_LAYER_RUN_DIR="${PC_LAYER_RUN_DIR:-/tmp/ol_pc_layer_k3_n3_m3_wide_targetblock/runs/pc_layer_k3_n3_m3_wide_targetblock_drt16}"
PC_LAYER_MACRO_NAME="${PC_LAYER_MACRO_NAME:-pc_layer_k3_n3_m3}"

DESIGN_DIR="$REPO_ROOT/physical/experimental/openlane/tiny_network_layers_3_3_3"
GRID_DIR="$REPO_ROOT/physical/experimental/openlane/pc_layer_grid_k3"
MACRO_PLACEMENT_CFG_SRC="${MACRO_PLACEMENT_CFG_SRC:-$DESIGN_DIR/macro_placement.cfg}"
PIN_ORDER_CFG_SRC="${PIN_ORDER_CFG_SRC:-}"
PC_LAYER_LEF="${PC_LAYER_LEF_OVERRIDE:-$PC_LAYER_RUN_DIR/results/signoff/$PC_LAYER_MACRO_NAME.lef}"
PC_LAYER_GDS="${PC_LAYER_GDS_OVERRIDE:-$PC_LAYER_RUN_DIR/results/signoff/$PC_LAYER_MACRO_NAME.gds}"
PC_LAYER_LIB="${PC_LAYER_LIB_OVERRIDE:-$PC_LAYER_RUN_DIR/results/signoff/$PC_LAYER_MACRO_NAME.lib}"
PC_LAYER_LEF_IS_PARENT="${PC_LAYER_LEF_IS_PARENT:-false}"

for artifact in "$PC_LAYER_LEF" "$PC_LAYER_GDS" "$PC_LAYER_LIB"; do
  if [[ ! -f "$artifact" ]]; then
    echo "Missing pc_layer macro artifact: $artifact" >&2
    echo "Run pc_layer_k3_n3_m3 wide targetblock first, or set PC_LAYER_RUN_DIR." >&2
    exit 1
  fi
done

mkdir -p "$WORK_DIR/src"
cp "$DESIGN_DIR"/src/*.v "$WORK_DIR/src/"
cp "$MACRO_PLACEMENT_CFG_SRC" "$WORK_DIR/macro_placement.cfg"
if [[ -n "$PIN_ORDER_CFG_SRC" ]]; then
  cp "$PIN_ORDER_CFG_SRC" "$WORK_DIR/pin_order.cfg"
  export FP_PIN_ORDER_CFG="$WORK_DIR/pin_order.cfg"
fi

if [[ "$PC_LAYER_LEF_IS_PARENT" == "true" ]]; then
  cp "$PC_LAYER_LEF" "$WORK_DIR/pc_layer_k3_n3_m3_parent.lef"
else
  python3 "$GRID_DIR/scripts/make_met4_only_lef.py" \
    "$PC_LAYER_LEF" \
    "$WORK_DIR/pc_layer_k3_n3_m3_parent.lef"
fi

export PC_LAYER_GDS
export PC_LAYER_LIB

python3 "$DESIGN_DIR/scripts/render_config.py" \
  "$DESIGN_DIR/config.json.in" \
  "$WORK_DIR/config.json" \
  "$WORK_DIR" \
  "$PC_LAYER_RUN_DIR"

echo "Prepared $WORK_DIR"
