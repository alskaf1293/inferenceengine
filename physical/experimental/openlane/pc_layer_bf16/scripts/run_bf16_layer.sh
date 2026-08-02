#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
OPENLANE_ROOT="${OPENLANE_ROOT:-/home/gregoryv/Documents/mortalcomputer/OpenLane}"
PDK_ROOT="${PDK_ROOT:-/home/gregoryv/.ciel}"
PDK="${PDK:-sky130A}"
OPENLANE_IMAGE="${OPENLANE_IMAGE:-ghcr.io/the-openroad-project/openlane:ff5509f65b17bfa4068d5336495ab1718987ff69-amd64}"

K="${K:-2}"
N="${N:-8}"
M="${M:-1}"
STREAM_ADAPTER="${STREAM_ADAPTER:-0}"
ACT_KIND="${ACT_KIND:-1}"
if [[ "$STREAM_ADAPTER" == "1" ]]; then
  DESIGN_NAME="pc_layer_bf16_stream_k${K}_n${N}_m${M}"
else
  DESIGN_NAME="pc_layer_bf16_k${K}_n${N}_m${M}"
fi
WORK_DIR="${WORK_DIR:-/tmp/ol_${DESIGN_NAME}}"
RUN_TAG="${RUN_TAG:-${DESIGN_NAME}_drt16}"
CPUS="${CPUS:-2}"
MEMORY="${MEMORY:-16g}"

"$REPO_ROOT/physical/experimental/openlane/pc_layer_bf16/scripts/generate_bf16_layer.py" \
  --k "$K" \
  --n "$N" \
  --m "$M" \
  --work-dir "$WORK_DIR" \
  --act-kind "$ACT_KIND" \
  $(if [[ "$STREAM_ADAPTER" == "1" ]]; then printf '%s' "--stream-adapter"; fi) \
  ${DIE_AREA:+--die-area "$DIE_AREA"} \
  ${CORE_AREA:+--core-area "$CORE_AREA"} \
  ${PL_TARGET_DENSITY:+--pl-target-density "$PL_TARGET_DENSITY"} \
  ${GRT_ADJUSTMENT:+--grt-adjustment "$GRT_ADJUSTMENT"} \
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
