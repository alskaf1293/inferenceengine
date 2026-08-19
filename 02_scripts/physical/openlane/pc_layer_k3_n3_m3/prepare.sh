#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
WORK_DIR="${WORK_DIR:-/tmp/ol_pc_layer_k3_n3_m3}"
NEURON_RUN_DIR="${NEURON_RUN_DIR:-/tmp/ol_neuron_core_single_back/runs/n3m3_macro_roomy}"
LAYER_SRC_FILE="${LAYER_SRC_FILE:-pc_layer_k3_n3_m3.v}"
NEURON_BLACKBOX_FILE="${NEURON_BLACKBOX_FILE:-neuron_core_single_back_n3m3_blackbox.v}"
NEURON_MACRO_NAME="${NEURON_MACRO_NAME:-neuron_core_single_back_n3m3}"

DESIGN_DIR="$REPO_ROOT/physical/experimental/openlane/pc_layer_k3_n3_m3"
GRID_DIR="$REPO_ROOT/physical/experimental/openlane/pc_layer_grid_k3"
MACRO_PLACEMENT_CFG_SRC="${MACRO_PLACEMENT_CFG_SRC:-$DESIGN_DIR/macro_placement.cfg}"
PIN_ORDER_CFG_SRC="${PIN_ORDER_CFG_SRC:-}"
resolve_artifact() {
  local final_path="$1"
  local signoff_path="$2"
  local fallback_path="$3"
  local label="$4"

  if [[ -s "$final_path" ]]; then
    echo "$final_path"
    return
  fi
  if [[ -s "$signoff_path" ]]; then
    echo "$signoff_path"
    return
  fi
  if [[ -n "$fallback_path" && -s "$fallback_path" ]]; then
    echo "$fallback_path"
    return
  fi

  echo "Missing neuron macro artifact: $label" >&2
  echo "  tried final:   $final_path" >&2
  echo "  tried signoff: $signoff_path" >&2
  if [[ -n "$fallback_path" ]]; then
    echo "  tried fallback: $fallback_path" >&2
  fi
  echo "Run neuron_core_single_back_n3m3 first, or set NEURON_RUN_DIR." >&2
  exit 1
}

NEURON_LEF="$(resolve_artifact \
  "$NEURON_RUN_DIR/results/final/lef/$NEURON_MACRO_NAME.lef" \
  "$NEURON_RUN_DIR/results/signoff/$NEURON_MACRO_NAME.lef" \
  "$NEURON_RUN_DIR/results/signoff/$NEURON_MACRO_NAME.openroad.lef" \
  "$NEURON_MACRO_NAME.lef")"
NEURON_GDS="$(resolve_artifact \
  "$NEURON_RUN_DIR/results/final/gds/$NEURON_MACRO_NAME.gds" \
  "$NEURON_RUN_DIR/results/signoff/$NEURON_MACRO_NAME.gds" \
  "" \
  "$NEURON_MACRO_NAME.gds")"
NEURON_LIB="$(resolve_artifact \
  "$NEURON_RUN_DIR/results/final/lib/$NEURON_MACRO_NAME.lib" \
  "$NEURON_RUN_DIR/results/signoff/$NEURON_MACRO_NAME.lib" \
  "" \
  "$NEURON_MACRO_NAME.lib")"

mkdir -p "$WORK_DIR/src"
cp "$DESIGN_DIR/src/$LAYER_SRC_FILE" "$WORK_DIR/src/"
cp "$DESIGN_DIR/src/$NEURON_BLACKBOX_FILE" "$WORK_DIR/src/"
cp "$MACRO_PLACEMENT_CFG_SRC" "$WORK_DIR/macro_placement.cfg"
if [[ -n "$PIN_ORDER_CFG_SRC" ]]; then
  cp "$PIN_ORDER_CFG_SRC" "$WORK_DIR/pin_order.cfg"
  export FP_PIN_ORDER_CFG="$WORK_DIR/pin_order.cfg"
fi

python3 "$GRID_DIR/scripts/make_met4_only_lef.py" \
  "$NEURON_LEF" \
  "$WORK_DIR/${NEURON_MACRO_NAME}_pdn_met4only.lef"

NEURON_GDS="$NEURON_GDS" NEURON_LIB="$NEURON_LIB" \
python3 "$DESIGN_DIR/scripts/render_config.py" \
  "$DESIGN_DIR/config.json.in" \
  "$WORK_DIR/config.json" \
  "$WORK_DIR" \
  "$NEURON_RUN_DIR"

echo "Prepared $WORK_DIR"
