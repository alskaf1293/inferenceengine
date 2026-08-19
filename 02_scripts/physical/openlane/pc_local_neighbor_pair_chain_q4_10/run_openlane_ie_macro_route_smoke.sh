#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
OPENLANE_ROOT="${OPENLANE_ROOT:-/home/gregoryv/Documents/mortalcomputer/OpenLane}"
PDK_ROOT="${PDK_ROOT:-/home/gregoryv/.ciel}"
PDK="${PDK:-sky130A}"
OPENLANE_IMAGE="${OPENLANE_IMAGE:-ghcr.io/the-openroad-project/openlane:ff5509f65b17bfa4068d5336495ab1718987ff69-amd64}"
DESIGN_DIR="$REPO_ROOT/physical/experimental/openlane/pc_local_neighbor_pair_chain_q4_10"
RUN_TAG="${RUN_TAG:-pc_ie_local_neighbor_route_smoke}"
CPUS="${CPUS:-4}"
MEMORY="${MEMORY:-16g}"

docker run --rm \
  --name "ol_${RUN_TAG}_$$" \
  --memory "$MEMORY" \
  --cpus "$CPUS" \
  -v /tmp:/tmp \
  -v "$REPO_ROOT:$REPO_ROOT" \
  -v "$PDK_ROOT:$PDK_ROOT" \
  -v "$OPENLANE_ROOT:/openlane" \
  -e PWD="$REPO_ROOT" \
  -e PDK_ROOT="$PDK_ROOT" \
  -e PDK="$PDK" \
  -e DESIGN_DIR="$DESIGN_DIR" \
  -e RUN_TAG="$RUN_TAG" \
  "$OPENLANE_IMAGE" \
  /openlane/flow.tcl \
    -interactive \
    -file "$DESIGN_DIR/scripts/ie_macro_route_smoke.tcl"
