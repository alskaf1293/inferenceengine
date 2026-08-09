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
DESIGN_SUFFIX=""
if [[ -n "${PACKET_IO:-}" ]]; then
  DESIGN_SUFFIX="_packetio"
elif [[ -n "${COMPACT_BACK_SUM:-}" && -n "${COMPACT_BACK_INPUT:-}" ]]; then
  DESIGN_SUFFIX="_compactio"
elif [[ -n "${COMPACT_BACK_SUM:-}" ]]; then
  DESIGN_SUFFIX="_backsum"
elif [[ -n "${COMPACT_BACK_INPUT:-}" ]]; then
  DESIGN_SUFFIX="_backsumin"
fi
DESIGN_NAME="pc_layer_q4_10_hardlane_k${K}_n${N}_m${M}_${ACT_NAME}${DESIGN_SUFFIX}"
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
  ${PARAM_SIDE:+--param-side "$PARAM_SIDE"} \
  ${GAMMA1_SIDE:+--gamma1-side "$GAMMA1_SIDE"} \
  ${HARDCODE_PARAMS:+--hardcode-params} \
  ${ALPHA_Q:+--alpha-q "$ALPHA_Q"} \
  ${GAMMA_Q:+--gamma-q "$GAMMA_Q"} \
  ${MARGIN_X:+--margin-x "$MARGIN_X"} \
  ${MARGIN_Y:+--margin-y "$MARGIN_Y"} \
  ${SPACING_X:+--spacing-x "$SPACING_X"} \
  ${SPACING_Y:+--spacing-y "$SPACING_Y"} \
  ${PLACEMENT_COLS:+--placement-cols "$PLACEMENT_COLS"} \
  ${STAGGER_X:+--stagger-x "$STAGGER_X"} \
  ${STAGGER_PHASE:+--stagger-phase "$STAGGER_PHASE"} \
  ${BOUNDARY:+--boundary "$BOUNDARY"} \
  ${COMPACT_BACK_SUM:+--compact-back-sum} \
  ${COMPACT_BACK_INPUT:+--compact-back-input} \
  ${PACKET_IO:+--packet-io} \
  ${PACKET_DATA_BITS:+--packet-data-bits "$PACKET_DATA_BITS"} \
  ${GRT_REPAIR_ANTENNAS:+--grt-repair-antennas "$GRT_REPAIR_ANTENNAS"} \
  ${GRT_OVERFLOW_ITERS:+--grt-overflow-iters "$GRT_OVERFLOW_ITERS"} \
  ${GLB_RESIZER_DESIGN:+--glb-resizer-design "$GLB_RESIZER_DESIGN"} \
  ${GLB_RESIZER_TIMING:+--glb-resizer-timing "$GLB_RESIZER_TIMING"} \
  ${SYNTH_BUFFER_DIRECT_WIRES:+--synth-buffer-direct-wires "$SYNTH_BUFFER_DIRECT_WIRES"} \
  ${PL_BUFFER_PORTS:+--pl-buffer-ports "$PL_BUFFER_PORTS"} \
  ${PL_RESIZER_DESIGN:+--pl-resizer-design "$PL_RESIZER_DESIGN"} \
  ${PL_RESIZER_TIMING:+--pl-resizer-timing "$PL_RESIZER_TIMING"} \
  ${PL_BASIC_PLACEMENT:+--pl-basic-placement "$PL_BASIC_PLACEMENT"} \
  ${RUN_FILL_INSERTION:+--run-fill-insertion "$RUN_FILL_INSERTION"} \
  ${RUN_TAP_DECAP_INSERTION:+--run-tap-decap-insertion "$RUN_TAP_DECAP_INSERTION"} \
  ${ROUTE_ONLY_PDN_OFF:+--route-only-pdn-off} \
  ${SYNTHETIC_CHILD_ABSTRACT:+--synthetic-child-abstract} \
  ${DIE_AREA:+--die-area "$DIE_AREA"} \
  ${CORE_AREA:+--core-area "$CORE_AREA"} \
  ${PL_TARGET_DENSITY:+--pl-target-density "$PL_TARGET_DENSITY"} \
  ${DRT_OPT_ITERS:+--drt-opt-iters "$DRT_OPT_ITERS"} \
  ${GRT_OBS:+--grt-obs "$GRT_OBS"}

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
