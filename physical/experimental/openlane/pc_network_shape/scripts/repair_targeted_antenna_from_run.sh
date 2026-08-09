#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
RUN_DIR="${RUN_DIR:?RUN_DIR is required}"
OPENLANE_ROOT="${OPENLANE_ROOT:-/home/gregoryv/Documents/mortalcomputer/OpenLane}"
PDK_ROOT="${PDK_ROOT:-/home/gregoryv/.ciel}"
PDK="${PDK:-sky130A}"
OPENLANE_IMAGE="${OPENLANE_IMAGE:-ghcr.io/the-openroad-project/openlane:ff5509f65b17bfa4068d5336495ab1718987ff69-amd64}"

if [[ ! -f "$RUN_DIR/config.tcl" ]]; then
  echo "Missing run config: $RUN_DIR/config.tcl" >&2
  exit 2
fi

DESIGN_NAME="${DESIGN_NAME:-}"
if [[ -z "$DESIGN_NAME" ]]; then
  DESIGN_NAME="$(python3 - "$RUN_DIR/reports/metrics.csv" <<'PY'
import csv
import sys
with open(sys.argv[1], newline="", encoding="ascii") as handle:
    row = next(csv.DictReader(handle))
print(row["design_name"])
PY
)"
fi

INPUT_ODB="${INPUT_ODB:-$RUN_DIR/results/routing/$DESIGN_NAME.odb}"
TARGET_PINS_FILE="${TARGET_PINS_FILE:-$RUN_DIR/reports/signoff/42-antenna_violators_pins.txt}"
OUT_PREFIX="${OUT_PREFIX:-/tmp/${DESIGN_NAME}_targeted_ant}"

if [[ ! -f "$INPUT_ODB" ]]; then
  echo "Missing input ODB: $INPUT_ODB" >&2
  exit 2
fi
if [[ ! -f "$TARGET_PINS_FILE" ]]; then
  echo "Missing antenna target pins file: $TARGET_PINS_FILE" >&2
  exit 2
fi

docker run --rm \
  -v /tmp:/tmp \
  -v "$REPO_ROOT:$REPO_ROOT" \
  -v "$PDK_ROOT:$PDK_ROOT" \
  -v "$OPENLANE_ROOT:/openlane" \
  -e PDK_ROOT="$PDK_ROOT" \
  -e PDK="$PDK" \
  -e RUN_CONFIG="$RUN_DIR/config.tcl" \
  -e INPUT_ODB="$INPUT_ODB" \
  -e TARGET_PINS_FILE="$TARGET_PINS_FILE" \
  -e OUT_PREFIX="$OUT_PREFIX" \
  -e TARGET_DIODE_COUNT="${TARGET_DIODE_COUNT:-1}" \
  -e TARGET_DIODE_STEP_X="${TARGET_DIODE_STEP_X:-920}" \
  -e TARGET_DIODE_OFFSET_X="${TARGET_DIODE_OFFSET_X:-0}" \
  -e TARGET_DIODE_OFFSET_Y="${TARGET_DIODE_OFFSET_Y:-0}" \
  -e RUN_DETAILED_PLACEMENT="${RUN_DETAILED_PLACEMENT:-1}" \
  -e REMOVE_FILLERS_BEFORE_DPL="${REMOVE_FILLERS_BEFORE_DPL:-0}" \
  -e SKIP_ANTENNA_CHECK="${SKIP_ANTENNA_CHECK:-0}" \
  "$OPENLANE_IMAGE" \
  openroad -exit "$REPO_ROOT/physical/experimental/openlane/pc_network_shape/scripts/insert_targeted_antenna_diodes.tcl"

ls -lh "$OUT_PREFIX".{odb,def,nl.v,antenna.openroad.log}
