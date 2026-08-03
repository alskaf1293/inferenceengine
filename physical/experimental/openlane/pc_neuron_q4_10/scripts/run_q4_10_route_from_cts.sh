#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
OPENLANE_ROOT="${OPENLANE_ROOT:-/home/gregoryv/Documents/mortalcomputer/OpenLane}"
PDK_ROOT="${PDK_ROOT:-/home/gregoryv/.ciel}"
PDK="${PDK:-sky130A}"
OPENLANE_IMAGE="${OPENLANE_IMAGE:-ghcr.io/the-openroad-project/openlane:ff5509f65b17bfa4068d5336495ab1718987ff69-amd64}"

WORK_DIR="${WORK_DIR:?set WORK_DIR to the OpenLane design directory}"
RUN_TAG="${RUN_TAG:?set RUN_TAG to the existing run tag}"
CPUS="${CPUS:-2}"
MEMORY="${MEMORY:-8g}"

docker_env=(
  -e "PWD=$REPO_ROOT"
  -e "PDK_ROOT=$PDK_ROOT"
  -e "PDK=$PDK"
  -e "WORK_DIR=$WORK_DIR"
  -e "RUN_TAG=$RUN_TAG"
)
for name in GRT_ADJUSTMENT GRT_OVERFLOW_ITERS GRT_ALLOW_CONGESTION DRT_OPT_ITERS ROUTING_CORES; do
  if [[ -n "${!name:-}" ]]; then
    docker_env+=(-e "$name=${!name}")
  fi
done

docker run --rm \
  --name "ol_route_${RUN_TAG}_$$" \
  --memory "$MEMORY" \
  --cpus "$CPUS" \
  -v /tmp:/tmp \
  -v "$REPO_ROOT:$REPO_ROOT" \
  -v "$PDK_ROOT:$PDK_ROOT" \
  -v "$OPENLANE_ROOT:/openlane" \
  "${docker_env[@]}" \
  "$OPENLANE_IMAGE" \
  tclsh "$REPO_ROOT/physical/experimental/openlane/pc_neuron_q4_10/scripts/route_from_cts.tcl"
