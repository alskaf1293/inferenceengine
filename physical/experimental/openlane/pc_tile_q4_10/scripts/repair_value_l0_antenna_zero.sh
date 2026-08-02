#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
OPENLANE_ROOT="${OPENLANE_ROOT:-/home/gregoryv/Documents/mortalcomputer/OpenLane}"
PDK_ROOT="${PDK_ROOT:-/home/gregoryv/.ciel}"
PDK="${PDK:-sky130A}"
OPENLANE_IMAGE="${OPENLANE_IMAGE:-ghcr.io/the-openroad-project/openlane:ff5509f65b17bfa4068d5336495ab1718987ff69-amd64}"

BASE_RUN="${BASE_RUN:-/tmp/ol_cartpole_value_l0_tile_q4_10_min_resizer_ant/runs/cartpole_value_l0_tile_q4_10_min_resizer_ant}"
OUT_DIR="${OUT_DIR:-/tmp/cartpole_value_l0_tile_ant_targets}"
OUT_PREFIX="${OUT_PREFIX:-$OUT_DIR/min_resizer_chain_22900_moved_route}"
mkdir -p "$OUT_DIR"

BASE_ODB="$BASE_RUN/tmp/routing/21-diodes_legalized.odb"
RUN_CONFIG="$BASE_RUN/config.tcl"
CHAIN_ODB="$OUT_DIR/min_resizer_net44_chain.odb"
MOVED_ODB="$OUT_DIR/min_resizer_chain_22900_moved.odb"

if [[ ! -f "$BASE_ODB" ]]; then
  echo "Missing base ODB: $BASE_ODB" >&2
  echo "Run the minimal/resizer value_l0 flow first." >&2
  exit 2
fi
if [[ ! -f "$RUN_CONFIG" ]]; then
  echo "Missing run config: $RUN_CONFIG" >&2
  exit 2
fi

docker run --rm \
  -v /tmp:/tmp \
  -v "$REPO_ROOT:$REPO_ROOT" \
  -v "$PDK_ROOT:$PDK_ROOT" \
  -v "$OPENLANE_ROOT:/openlane" \
  -e PDK_ROOT="$PDK_ROOT" \
  -e PDK="$PDK" \
  -e INPUT_ODB="$BASE_ODB" \
  -e OUT_ODB="$CHAIN_ODB" \
  -e DRIVER_PIN=input44/X \
  -e LOAD_PINS=_21076_/A1,_21092_/A1 \
  -e BUFFER_POINTS=300000:840000,520000:760000,735000:690000 \
  -e RUN_DETAILED_PLACEMENT=1 \
  "$OPENLANE_IMAGE" \
  openroad -exit "$REPO_ROOT/physical/experimental/openlane/pc_tile_q4_10/scripts/split_net_with_buffer_chain.tcl"

docker run --rm \
  -v /tmp:/tmp \
  -v "$REPO_ROOT:$REPO_ROOT" \
  -v "$PDK_ROOT:$PDK_ROOT" \
  -v "$OPENLANE_ROOT:/openlane" \
  -e PDK_ROOT="$PDK_ROOT" \
  -e PDK="$PDK" \
  -e INPUT_ODB="$CHAIN_ODB" \
  -e OUT_ODB="$MOVED_ODB" \
  -e MOVE_INSTANCES=_22900_:625000:516800 \
  -e RUN_DETAILED_PLACEMENT=1 \
  "$OPENLANE_IMAGE" \
  openroad -exit "$REPO_ROOT/physical/experimental/openlane/pc_tile_q4_10/scripts/move_instances_in_odb.tcl"

docker run --rm \
  -v /tmp:/tmp \
  -v "$REPO_ROOT:$REPO_ROOT" \
  -v "$PDK_ROOT:$PDK_ROOT" \
  -v "$OPENLANE_ROOT:/openlane" \
  -e PDK_ROOT="$PDK_ROOT" \
  -e PDK="$PDK" \
  -e RUN_CONFIG="$RUN_CONFIG" \
  -e INPUT_ODB="$MOVED_ODB" \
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

echo "DRT report: $OUT_PREFIX.drc"
echo "Antenna report: $OUT_PREFIX.antenna.openroad.log"
