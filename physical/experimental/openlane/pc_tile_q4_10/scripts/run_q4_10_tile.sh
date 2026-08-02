#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
OPENLANE_ROOT="${OPENLANE_ROOT:-/home/gregoryv/Documents/mortalcomputer/OpenLane}"
PDK_ROOT="${PDK_ROOT:-/home/gregoryv/.ciel}"
PDK="${PDK:-sky130A}"
OPENLANE_IMAGE="${OPENLANE_IMAGE:-ghcr.io/the-openroad-project/openlane:ff5509f65b17bfa4068d5336495ab1718987ff69-amd64}"

KERNEL="${KERNEL:-value}"
LAYER="${LAYER:-0}"
DESIGN_NAME="cartpole_${KERNEL}_l${LAYER}_tile_q4_10"
WORK_DIR="${WORK_DIR:-/tmp/ol_${DESIGN_NAME}}"
RUN_TAG="${RUN_TAG:-${DESIGN_NAME}_drt16}"
CPUS="${CPUS:-2}"
MEMORY="${MEMORY:-10g}"
CORE_VARIANT="${CORE_VARIANT:-original}"

"$REPO_ROOT/physical/experimental/openlane/pc_tile_q4_10/scripts/generate_q4_10_tile.py" \
  --kernel "$KERNEL" \
  --layer "$LAYER" \
  --work-dir "$WORK_DIR" \
  ${DIE_AREA:+--die-area "$DIE_AREA"} \
  ${CORE_AREA:+--core-area "$CORE_AREA"} \
  ${PL_TARGET_DENSITY:+--pl-target-density "$PL_TARGET_DENSITY"} \
  ${GRT_ADJUSTMENT:+--grt-adjustment "$GRT_ADJUSTMENT"} \
  ${DRT_OPT_ITERS:+--drt-opt-iters "$DRT_OPT_ITERS"} \
  ${GRT_REPAIR_ANTENNAS:+--grt-repair-antennas} \
  ${GRT_MAX_DIODE_INS_ITERS:+--grt-max-diode-ins-iters "$GRT_MAX_DIODE_INS_ITERS"} \
  ${RUN_HEURISTIC_DIODE_INSERTION:+--heuristic-diodes} \
  ${DIODE_ON_PORTS:+--diode-on-ports "$DIODE_ON_PORTS"} \
  ${DIODE_PADDING:+--diode-padding "$DIODE_PADDING"} \
  ${ENABLE_RESIZERS:+--enable-resizers} \
  ${SIGNOFF_MINIMAL_IO:+--minimal-io} \
  --core-variant "$CORE_VARIANT"

docker run --rm \
  --name "ol_${RUN_TAG}_$$" \
  --memory "$MEMORY" \
  --cpus "$CPUS" \
  -v /tmp:/tmp \
  -v "$REPO_ROOT:$REPO_ROOT" \
  -v "$PDK_ROOT:$PDK_ROOT" \
  -v "$OPENLANE_ROOT:/openlane" \
  -e PDK_ROOT="$PDK_ROOT" \
  -e PDK="$PDK" \
  "$OPENLANE_IMAGE" \
  /openlane/flow.tcl -design "$WORK_DIR" -tag "$RUN_TAG" -overwrite
