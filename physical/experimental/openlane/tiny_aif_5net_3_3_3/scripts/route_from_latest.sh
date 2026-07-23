#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
OPENLANE_ROOT="${OPENLANE_ROOT:-/home/gregoryv/Documents/mortalcomputer/OpenLane}"
PDK_ROOT="${PDK_ROOT:-/home/gregoryv/.ciel}"
OPENLANE_IMAGE="${OPENLANE_IMAGE:-ghcr.io/the-openroad-project/openlane:ff5509f65b17bfa4068d5336495ab1718987ff69-amd64}"
RUN_DIR="${RUN_DIR:-/tmp/ol_tiny_aif_5net_3_3_3_macro_array/runs/tiny_aif_5net_3_3_3_macro_array_drt32}"
RUN_CONFIG="${RUN_CONFIG:-$RUN_DIR/config.tcl}"
INPUT_ODB="${INPUT_ODB:-$RUN_DIR/tmp/placement/7-global.odb}"
OUT_PREFIX="${OUT_PREFIX:-/tmp/tiny_aif_5net_3_3_3_macro_array_route}"

docker run --rm \
  -v /tmp:/tmp \
  -v "$REPO_ROOT:$REPO_ROOT" \
  -v "$PDK_ROOT:$PDK_ROOT" \
  -v "$OPENLANE_ROOT:/openlane" \
  -e RUN_CONFIG="$RUN_CONFIG" \
  -e INPUT_ODB="$INPUT_ODB" \
  -e INPUT_DEF="${INPUT_DEF:-}" \
  -e MERGED_LEF_OVERRIDE="${MERGED_LEF_OVERRIDE:-}" \
  -e OUT_PREFIX="$OUT_PREFIX" \
  -e GRT_OVERFLOW_ITERS_OVERRIDE="${GRT_OVERFLOW_ITERS_OVERRIDE:-}" \
  -e DRT_OPT_ITERS_OVERRIDE="${DRT_OPT_ITERS_OVERRIDE:-}" \
  -e ROUTING_CORES_OVERRIDE="${ROUTING_CORES_OVERRIDE:-}" \
  -e ROUTING_MAX_LAYER_OVERRIDE="${ROUTING_MAX_LAYER_OVERRIDE:-}" \
  -e GRT_ONLY="${GRT_ONLY:-0}" \
  -e ROUTE_REPAIR_ANTENNAS="${ROUTE_REPAIR_ANTENNAS:-0}" \
  -e DRT_ANTENNA_REPAIR_ITERS="${DRT_ANTENNA_REPAIR_ITERS:-}" \
  -e DRT_ANTENNA_RATIO_MARGIN="${DRT_ANTENNA_RATIO_MARGIN:-}" \
  -e DRT_ALLOW_REPAIR_ANTENNA_ERROR="${DRT_ALLOW_REPAIR_ANTENNA_ERROR:-0}" \
  "$OPENLANE_IMAGE" \
  openroad -exit "$REPO_ROOT/physical/experimental/openlane/tiny_aif_5net_3_3_3/scripts/route_from_placed.tcl"

if [[ "${GRT_ONLY:-0}" == "1" ]]; then
  ls -lh "$OUT_PREFIX".guide
else
  ls -lh "$OUT_PREFIX".{odb,def,lef,nl.v,drc,guide}
fi
