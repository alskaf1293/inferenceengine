#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
OPENLANE_ROOT="${OPENLANE_ROOT:-/home/gregoryv/Documents/mortalcomputer/OpenLane}"
PDK_ROOT="${PDK_ROOT:-/home/gregoryv/.ciel}"
PDK="${PDK:-sky130A}"
OPENLANE_IMAGE="${OPENLANE_IMAGE:-ghcr.io/the-openroad-project/openlane:ff5509f65b17bfa4068d5336495ab1718987ff69-amd64}"

BASE_RUN="${BASE_RUN:-/tmp/ol_neuron_q4_10_n4_m2_linear_lite_antrepair_700x550/runs/neuron_core_single_back_q4_10_n4_m2_linear_lite_antrepair_700x550_drt16}"
OUT_DIR="${OUT_DIR:-/tmp/q4_10_lite_lane_ant_targets}"
OUT_PREFIX="${OUT_PREFIX:-$OUT_DIR/lite_preroute_targetdiode1_route}"
TARGET_PINS_FILE="${TARGET_PINS_FILE:-$REPO_ROOT/physical/experimental/openlane/pc_neuron_q4_10/targets/lite_n4_m2_antrepair_pins.txt}"
DESIGN_NAME="neuron_core_single_back_q4_10_n4_m2_linear_lite"

mkdir -p "$OUT_DIR"

BASE_ODB="$BASE_RUN/tmp/routing/15-diodes_legalized.odb"
RUN_CONFIG="$BASE_RUN/config.tcl"
PATCH_PREFIX="$OUT_DIR/lite_preroute_targetdiode1"

if [[ ! -f "$BASE_ODB" ]]; then
  echo "Missing base ODB: $BASE_ODB" >&2
  echo "Run the N=4,M=2 CORE_VARIANT=lite antenna-repair OpenLane flow first." >&2
  exit 2
fi
if [[ ! -f "$RUN_CONFIG" ]]; then
  echo "Missing run config: $RUN_CONFIG" >&2
  exit 2
fi
if [[ ! -f "$TARGET_PINS_FILE" ]]; then
  echo "Missing target pins file: $TARGET_PINS_FILE" >&2
  exit 2
fi

docker run --rm \
  -v /tmp:/tmp \
  -v "$REPO_ROOT:$REPO_ROOT" \
  -v "$PDK_ROOT:$PDK_ROOT" \
  -v "$OPENLANE_ROOT:/openlane" \
  -e PDK_ROOT="$PDK_ROOT" \
  -e PDK="$PDK" \
  -e RUN_CONFIG="$RUN_CONFIG" \
  -e INPUT_ODB="$BASE_ODB" \
  -e TARGET_PINS_FILE="$TARGET_PINS_FILE" \
  -e OUT_PREFIX="$PATCH_PREFIX" \
  -e TARGET_DIODE_COUNT=1 \
  -e RUN_DETAILED_PLACEMENT=1 \
  -e SKIP_ANTENNA_CHECK=1 \
  "$OPENLANE_IMAGE" \
  openroad -exit "$REPO_ROOT/physical/experimental/openlane/pc_network_shape/scripts/insert_targeted_antenna_diodes.tcl"

docker run --rm \
  -v /tmp:/tmp \
  -v "$REPO_ROOT:$REPO_ROOT" \
  -v "$PDK_ROOT:$PDK_ROOT" \
  -v "$OPENLANE_ROOT:/openlane" \
  -e PDK_ROOT="$PDK_ROOT" \
  -e PDK="$PDK" \
  -e RUN_CONFIG="$RUN_CONFIG" \
  -e INPUT_ODB="$PATCH_PREFIX.odb" \
  -e OUT_PREFIX="$OUT_PREFIX" \
  -e ROUTE_REPAIR_ANTENNAS=1 \
  -e DRT_ANTENNA_REPAIR_ITERS=50 \
  -e DRT_ANTENNA_RATIO_MARGIN=100 \
  -e DRT_ALLOW_REPAIR_ANTENNA_ERROR=1 \
  -e DRT_OPT_ITERS_OVERRIDE=16 \
  "$OPENLANE_IMAGE" \
  openroad -exit "$REPO_ROOT/physical/experimental/openlane/tiny_aif_5net_3_3_3/scripts/route_from_placed.tcl"

docker run --rm \
  -v /tmp:/tmp \
  -v "$REPO_ROOT:$REPO_ROOT" \
  -v "$PDK_ROOT:$PDK_ROOT" \
  -v "$OPENLANE_ROOT:/openlane" \
  -e PDK_ROOT="$PDK_ROOT" \
  -e PDK="$PDK" \
  -e RUN_CONFIG="$RUN_CONFIG" \
  -e INPUT_ODB="$OUT_PREFIX.odb" \
  -e INPUT_DEF="$OUT_PREFIX.def" \
  -e OUTPUT_LOG="$OUT_PREFIX.antenna.openroad.log" \
  "$OPENLANE_IMAGE" \
  openroad -exit "$REPO_ROOT/physical/experimental/openlane/tiny_aif_5net_3_3_3/scripts/check_antenna_from_def.tcl"

docker run --rm \
  -v /tmp:/tmp \
  -v "$REPO_ROOT:$REPO_ROOT" \
  -v "$PDK_ROOT:$PDK_ROOT" \
  -v "$OPENLANE_ROOT:/openlane" \
  "$OPENLANE_IMAGE" \
  klayout -b \
    -rm "$REPO_ROOT/physical/experimental/openlane/tiny_network_layers_3_3_3/scripts/klayout_stream_out_direct.py" \
    -rd output="$OUT_PREFIX.klayout.gds" \
    -rd lyt="$PDK_ROOT/sky130A/libs.tech/klayout/tech/sky130A.lyt" \
    -rd lym="$PDK_ROOT/sky130A/libs.tech/klayout/tech/sky130A.map" \
    -rd lyp="$PDK_ROOT/sky130A/libs.tech/klayout/tech/sky130A.lyp" \
    -rd design_name="$DESIGN_NAME" \
    -rd input_lefs="$BASE_RUN/tmp/merged.nom.lef" \
    -rd input_gds_files="$PDK_ROOT/sky130A/libs.ref/sky130_fd_sc_hd/gds/sky130_fd_sc_hd.gds" \
    -rd seal_gds=NULL \
    -rd clear_cells=0 \
    -rd input="$OUT_PREFIX.def"

echo "DRT report: $OUT_PREFIX.drc"
echo "Antenna report: $OUT_PREFIX.antenna.openroad.log"
echo "GDS: $OUT_PREFIX.klayout.gds"
