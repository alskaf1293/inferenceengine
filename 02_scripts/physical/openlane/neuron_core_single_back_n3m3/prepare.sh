#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
OPENLANE_ROOT="${OPENLANE_ROOT:-/home/gregoryv/Documents/mortalcomputer/OpenLane}"
WORK_DIR="${WORK_DIR:-/tmp/ol_neuron_core_single_back}"
WRAPPER_FILE="${WRAPPER_FILE:-neuron_core_single_back_n3m3_wrapper.v}"

DESIGN_DIR="$REPO_ROOT/physical/experimental/openlane/neuron_core_single_back_n3m3"
STOCK_SYNTH="$OPENLANE_ROOT/scripts/yosys/synth.tcl"

if [[ ! -f "$STOCK_SYNTH" ]]; then
  echo "Missing OpenLane synth script: $STOCK_SYNTH" >&2
  exit 1
fi

if [[ ! -f "$REPO_ROOT/runs/synth/neuron_core_single_back_sv2v.v" ]]; then
  echo "Missing sv2v source: $REPO_ROOT/runs/synth/neuron_core_single_back_sv2v.v" >&2
  echo "Generate or restore that file before running this experimental flow." >&2
  exit 1
fi

mkdir -p "$WORK_DIR/src"
cp "$DESIGN_DIR/src/$WRAPPER_FILE" "$WORK_DIR/src/"
cp "$DESIGN_DIR/src/aldffe_pnp_sync_map.v" "$WORK_DIR/"

python3 "$DESIGN_DIR/scripts/patch_synth_for_aldffe.py" \
  "$STOCK_SYNTH" \
  "$WORK_DIR/synth_no_share.tcl" \
  "$WORK_DIR/aldffe_pnp_sync_map.v"

python3 "$DESIGN_DIR/scripts/render_config.py" \
  "$DESIGN_DIR/config.json.in" \
  "$WORK_DIR/config.json" \
  "$REPO_ROOT" \
  "$WORK_DIR"

echo "Prepared $WORK_DIR"
