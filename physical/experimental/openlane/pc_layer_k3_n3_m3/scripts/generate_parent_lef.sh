#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
OPENLANE_IMAGE="${OPENLANE_IMAGE:-ghcr.io/the-openroad-project/openlane:ff5509f65b17bfa4068d5336495ab1718987ff69-amd64}"
INPUT_ODB="${INPUT_ODB:?INPUT_ODB is required}"
RAW_LEF="${RAW_LEF:-/tmp/pc_layer_k3_n3_m3_mortality.openroad.lef}"
OUT_LEF="${OUT_LEF:-/tmp/pc_layer_k3_n3_m3_mortality.parent.lef}"

docker run --rm \
  -v /tmp:/tmp \
  -v "$REPO_ROOT:$REPO_ROOT" \
  -e INPUT_ODB="$INPUT_ODB" \
  -e OUTPUT_LEF="$RAW_LEF" \
  "$OPENLANE_IMAGE" \
  openroad -exit "$REPO_ROOT/physical/experimental/openlane/neuron_core_single_back_n3m3/scripts/write_abstract_lef_from_odb.tcl"

SYNTHESIZE_BOUNDARY_SIGNAL_PINS="${SYNTHESIZE_BOUNDARY_SIGNAL_PINS:-true}" \
COLLAPSE_OBS_FOR_PARENT="${COLLAPSE_OBS_FOR_PARENT:-true}" \
OBS_COLLAPSE_INSET="${OBS_COLLAPSE_INSET:-8.000}" \
BOUNDARY_PIN_WIDTH="${BOUNDARY_PIN_WIDTH:-0.920}" \
BOUNDARY_PIN_DEPTH="${BOUNDARY_PIN_DEPTH:-0.920}" \
BOUNDARY_PIN_LAYOUT="${BOUNDARY_PIN_LAYOUT:-banded}" \
python3 "$REPO_ROOT/physical/experimental/openlane/pc_layer_grid_k3/scripts/make_met4_only_lef.py" \
  "$RAW_LEF" \
  "$OUT_LEF"

echo "Generated parent LEF: $OUT_LEF"
