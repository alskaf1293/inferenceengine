#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
WORK_DIR="${WORK_DIR:-/tmp/ol_tiny_network_2_3_2}"
NEURON_RUN_DIR="${NEURON_RUN_DIR:-/tmp/ol_neuron_core_single_back/runs/n3m3_macro_roomy}"

DESIGN_DIR="$REPO_ROOT/physical/experimental/openlane/tiny_network_2_3_2"
GRID_DIR="$REPO_ROOT/physical/experimental/openlane/pc_layer_grid_k3"
MACRO_PLACEMENT_CFG_SRC="${MACRO_PLACEMENT_CFG_SRC:-$DESIGN_DIR/macro_placement.cfg}"
NEURON_LEF="$NEURON_RUN_DIR/results/final/lef/neuron_core_single_back_n3m3.lef"
NEURON_GDS="$NEURON_RUN_DIR/results/final/gds/neuron_core_single_back_n3m3.gds"
NEURON_LIB="$NEURON_RUN_DIR/results/final/lib/neuron_core_single_back_n3m3.lib"

for artifact in "$NEURON_LEF" "$NEURON_GDS" "$NEURON_LIB"; do
  if [[ ! -f "$artifact" ]]; then
    echo "Missing neuron macro artifact: $artifact" >&2
    echo "Run neuron_core_single_back_n3m3 first, or set NEURON_RUN_DIR." >&2
    exit 1
  fi
done

mkdir -p "$WORK_DIR/src"
cp "$DESIGN_DIR/src/tiny_network_2_3_2.v" "$WORK_DIR/src/"
cp "$DESIGN_DIR/src/neuron_core_single_back_n3m3_blackbox.v" "$WORK_DIR/src/"
cp "$MACRO_PLACEMENT_CFG_SRC" "$WORK_DIR/macro_placement.cfg"

python3 "$GRID_DIR/scripts/make_met4_only_lef.py" \
  "$NEURON_LEF" \
  "$WORK_DIR/neuron_core_single_back_n3m3_pdn_met4only.lef"

python3 "$DESIGN_DIR/scripts/render_config.py" \
  "$DESIGN_DIR/config.json.in" \
  "$WORK_DIR/config.json" \
  "$WORK_DIR" \
  "$NEURON_RUN_DIR"

echo "Prepared $WORK_DIR"
