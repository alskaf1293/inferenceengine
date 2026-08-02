#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
OPENLANE_ROOT="${OPENLANE_ROOT:-/home/gregoryv/Documents/mortalcomputer/OpenLane}"
PDK_ROOT="${PDK_ROOT:-/home/gregoryv/.ciel}"
PDK="${PDK:-sky130A}"
OPENLANE_IMAGE="${OPENLANE_IMAGE:-ghcr.io/the-openroad-project/openlane:ff5509f65b17bfa4068d5336495ab1718987ff69-amd64}"

K="${K:-8}"
N="${N:-4}"
M="${M:-2}"
ACT_KIND="${ACT_KIND:-1}"
ACT_NAME="$([[ "$ACT_KIND" == "1" ]] && printf relu || printf linear)"
DESIGN_NAME="pc_layer_q4_12_k${K}_n${N}_m${M}_${ACT_NAME}"
WORK_DIR="${WORK_DIR:-/tmp/ol_${DESIGN_NAME}}"
RUN_TAG="${RUN_TAG:-${DESIGN_NAME}_drt16}"
NEURON_RUN_DIR="${NEURON_RUN_DIR:-/tmp/ol_neuron_core_single_back_q4_12_n${N}_m${M}_${ACT_NAME}_compact_700x550/runs/neuron_core_single_back_q4_12_n${N}_m${M}_${ACT_NAME}_compact_700x550_drt16}"
CPUS="${CPUS:-2}"
MEMORY="${MEMORY:-8g}"

"$REPO_ROOT/physical/experimental/openlane/pc_layer_q4_12/scripts/generate_q4_12_layer.py" \
  --k "$K" \
  --n "$N" \
  --m "$M" \
  --act-kind "$ACT_KIND" \
  --work-dir "$WORK_DIR" \
  --neuron-run-dir "$NEURON_RUN_DIR" \
  ${DIE_AREA:+--die-area "$DIE_AREA"} \
  ${CORE_AREA:+--core-area "$CORE_AREA"} \
  ${PL_TARGET_DENSITY:+--pl-target-density "$PL_TARGET_DENSITY"} \
  ${DRT_OPT_ITERS:+--drt-opt-iters "$DRT_OPT_ITERS"}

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
