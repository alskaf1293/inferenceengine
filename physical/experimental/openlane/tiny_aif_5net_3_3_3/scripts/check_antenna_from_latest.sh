#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
OPENLANE_ROOT="${OPENLANE_ROOT:-/home/gregoryv/Documents/mortalcomputer/OpenLane}"
PDK_ROOT="${PDK_ROOT:-/home/gregoryv/.ciel}"
OPENLANE_IMAGE="${OPENLANE_IMAGE:-efabless/openlane:latest}"
RUN_DIR="${RUN_DIR:-/tmp/ol_tiny_aif_5net_3_3_3_macro_array/runs/tiny_aif_5net_3_3_3_macro_array_drt32}"
RUN_CONFIG="${RUN_CONFIG:-$RUN_DIR/config.tcl}"
INPUT_ODB="${INPUT_ODB:-/tmp/tiny_aif_5net_3_3_3_macro_array_route_latest_cts.odb}"
OUTPUT_LOG="${OUTPUT_LOG:-/tmp/tiny_aif_5net_3_3_3_macro_array_route_latest_cts.antenna.openroad.log}"

docker run --rm \
  -v /tmp:/tmp \
  -v "$REPO_ROOT:$REPO_ROOT" \
  -v "$PDK_ROOT:$PDK_ROOT" \
  -v "$OPENLANE_ROOT:/openlane" \
  -e RUN_CONFIG="$RUN_CONFIG" \
  -e INPUT_ODB="$INPUT_ODB" \
  -e OUTPUT_LOG="$OUTPUT_LOG" \
  "$OPENLANE_IMAGE" \
  openroad -exit "$REPO_ROOT/physical/experimental/openlane/tiny_aif_5net_3_3_3/scripts/check_antenna_from_route.tcl"

ls -lh "$OUTPUT_LOG"
