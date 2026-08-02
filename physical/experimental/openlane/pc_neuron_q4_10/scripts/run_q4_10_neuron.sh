#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
OPENLANE_ROOT="${OPENLANE_ROOT:-/home/gregoryv/Documents/mortalcomputer/OpenLane}"
PDK_ROOT="${PDK_ROOT:-/home/gregoryv/.ciel}"
PDK="${PDK:-sky130A}"
OPENLANE_IMAGE="${OPENLANE_IMAGE:-ghcr.io/the-openroad-project/openlane:ff5509f65b17bfa4068d5336495ab1718987ff69-amd64}"

N="${N:-8}"
M="${M:-1}"
ACT_KIND="${ACT_KIND:-1}"
CORE_VARIANT="${CORE_VARIANT:-original}"
ACT_NAME="$([[ "$ACT_KIND" == "1" ]] && printf relu || printf linear)"
VARIANT_SUFFIX=""
if [[ "$CORE_VARIANT" != "original" ]]; then
  VARIANT_SUFFIX="_${CORE_VARIANT}"
fi
DESIGN_NAME="neuron_core_single_back_q4_10_n${N}_m${M}_${ACT_NAME}${VARIANT_SUFFIX}"
WORK_DIR="${WORK_DIR:-/tmp/ol_${DESIGN_NAME}}"
RUN_TAG="${RUN_TAG:-${DESIGN_NAME}_drt16}"
CPUS="${CPUS:-2}"
MEMORY="${MEMORY:-8g}"

"$REPO_ROOT/physical/experimental/openlane/pc_neuron_q4_10/scripts/generate_q4_10_neuron.py" \
  --n "$N" \
  --m "$M" \
  --act-kind "$ACT_KIND" \
  --core-variant "$CORE_VARIANT" \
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
  ${DIODE_PADDING:+--diode-padding "$DIODE_PADDING"}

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
