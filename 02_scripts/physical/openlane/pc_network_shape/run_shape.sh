#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
WORK_DIR="${WORK_DIR:-/tmp/ol_pc_network_shape}"
RUN_TAG="${RUN_TAG:-shape_run}"
OPENLANE_ROOT="${OPENLANE_ROOT:-/home/gregoryv/Documents/mortalcomputer/OpenLane}"
PDK_ROOT="${PDK_ROOT:-/home/gregoryv/.ciel}"
PDK="${PDK:-sky130A}"
OPENLANE_IMAGE="${OPENLANE_IMAGE:-ghcr.io/the-openroad-project/openlane:ff5509f65b17bfa4068d5336495ab1718987ff69-amd64}"
OPENLANE_DOCKER_ARGS="${OPENLANE_DOCKER_ARGS:-}"
OPENLANE_CONTAINER_NAME="${OPENLANE_CONTAINER_NAME:-}"
FLOW_TCL="/openlane/flow.tcl"

if [[ ! -f "$WORK_DIR/config.json" ]]; then
  echo "Missing generated OpenLane config: $WORK_DIR/config.json" >&2
  echo "Run generate_shape_design.py first." >&2
  exit 1
fi

read -r -a EXTRA_DOCKER_ARGS <<< "$OPENLANE_DOCKER_ARGS"
CONTAINER_NAME_ARGS=()
if [[ -n "$OPENLANE_CONTAINER_NAME" ]]; then
  CONTAINER_NAME_ARGS=(--name "$OPENLANE_CONTAINER_NAME")
fi
OPENLANE_MOUNT_ARGS=(-v "$OPENLANE_ROOT:/openlane")
ROUTING_PATCH_ARGS=()
if [[ -f "$WORK_DIR/routing_cartpole_patch.tcl" ]]; then
  OPENLANE_MOUNT_ARGS=()
  FLOW_TCL="$WORK_DIR/flow_with_routing_patch.tcl"
  cp "$OPENLANE_ROOT/flow.tcl" "$FLOW_TCL"
  sed -i "s|^set ::env(OPENLANE_ROOT).*|set ::env(OPENLANE_ROOT) /openlane|" "$FLOW_TCL"
  sed -i "/package require openlane/a source $WORK_DIR/routing_cartpole_patch.tcl" "$FLOW_TCL"
  ROUTING_PATCH_ARGS=(
    -v "$WORK_DIR/routing_cartpole_patch.tcl:/openlane/scripts/tcl_commands/routing.tcl:ro"
  )
  if [[ -f "$WORK_DIR/routing_base.tcl" ]]; then
    ROUTING_PATCH_ARGS+=(
      -v "$WORK_DIR/routing_base.tcl:/openlane/scripts/tcl_commands/routing_base.tcl:ro"
    )
  fi
fi

docker run --rm \
  "${CONTAINER_NAME_ARGS[@]}" \
  "${EXTRA_DOCKER_ARGS[@]}" \
  -v /tmp:/tmp \
  -v "$REPO_ROOT:$REPO_ROOT" \
  -v "$PDK_ROOT:$PDK_ROOT" \
  "${OPENLANE_MOUNT_ARGS[@]}" \
  "${ROUTING_PATCH_ARGS[@]}" \
  -e PDK_ROOT="$PDK_ROOT" \
  -e PDK="$PDK" \
  -e PWD="$REPO_ROOT" \
  "$OPENLANE_IMAGE" \
  "$FLOW_TCL" -design "$WORK_DIR" -tag "$RUN_TAG" -overwrite
