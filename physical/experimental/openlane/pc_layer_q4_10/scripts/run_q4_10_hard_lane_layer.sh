#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
OPENLANE_ROOT="${OPENLANE_ROOT:-/home/gregoryv/Documents/mortalcomputer/OpenLane}"
PDK_ROOT="${PDK_ROOT:-/home/gregoryv/.ciel}"
PDK="${PDK:-sky130A}"
OPENLANE_IMAGE="${OPENLANE_IMAGE:-ghcr.io/the-openroad-project/openlane:ff5509f65b17bfa4068d5336495ab1718987ff69-amd64}"

K="${K:-2}"
N="${N:-4}"
M="${M:-2}"
ACT_KIND="${ACT_KIND:-0}"
ACT_NAME="$([[ "$ACT_KIND" == "1" ]] && printf relu || printf linear)"
DESIGN_NAME="pc_layer_q4_10_hardlane_k${K}_n${N}_m${M}_${ACT_NAME}"
WORK_DIR="${WORK_DIR:-/tmp/ol_${DESIGN_NAME}}"
RUN_TAG="${RUN_TAG:-${DESIGN_NAME}_drt16}"
MACRO_NAME="${MACRO_NAME:-neuron_core_single_back_q4_10_n4_m2_linear_lite}"
MACRO_LEF="${MACRO_LEF:-/tmp/q4_10_lite_lane_ant_targets/lite_preroute_targetdiode1_route.lef}"
MACRO_GDS="${MACRO_GDS:-/tmp/q4_10_lite_lane_ant_targets/lite_preroute_targetdiode1_route.klayout.gds}"
BASE_RUN="${BASE_RUN:-/tmp/ol_neuron_q4_10_n4_m2_linear_lite_antrepair_700x550/runs/neuron_core_single_back_q4_10_n4_m2_linear_lite_antrepair_700x550_drt16}"
MACRO_LIB="${MACRO_LIB:-$BASE_RUN/results/final/lib/$MACRO_NAME.lib}"
CPUS="${CPUS:-2}"
MEMORY="${MEMORY:-8g}"
PLACEMENT_STYLE="${PLACEMENT_STYLE:-column}"

"$REPO_ROOT/physical/experimental/openlane/pc_layer_q4_10/scripts/generate_q4_10_hard_lane_layer.py" \
  --k "$K" \
  --n "$N" \
  --m "$M" \
  --act-kind "$ACT_KIND" \
  --work-dir "$WORK_DIR" \
  --macro-name "$MACRO_NAME" \
  --macro-lef "$MACRO_LEF" \
  --macro-gds "$MACRO_GDS" \
  --macro-lib "$MACRO_LIB" \
  --placement-style "$PLACEMENT_STYLE" \
  ${CONTROL_SIDE:+--control-side "$CONTROL_SIDE"} \
  ${MARGIN_X:+--margin-x "$MARGIN_X"} \
  ${MARGIN_Y:+--margin-y "$MARGIN_Y"} \
  ${SPACING_X:+--spacing-x "$SPACING_X"} \
  ${SPACING_Y:+--spacing-y "$SPACING_Y"} \
  ${PLACEMENT_COLS:+--placement-cols "$PLACEMENT_COLS"} \
  ${BOUNDARY:+--boundary "$BOUNDARY"} \
  ${GRT_REPAIR_ANTENNAS:+--grt-repair-antennas "$GRT_REPAIR_ANTENNAS"} \
  ${GLB_RESIZER_DESIGN:+--glb-resizer-design "$GLB_RESIZER_DESIGN"} \
  ${GLB_RESIZER_TIMING:+--glb-resizer-timing "$GLB_RESIZER_TIMING"} \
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
  -e PWD="$REPO_ROOT" \
  -e PDK_ROOT="$PDK_ROOT" \
  -e PDK="$PDK" \
  "$OPENLANE_IMAGE" \
  /openlane/flow.tcl -design "$WORK_DIR" -tag "$RUN_TAG" -overwrite
