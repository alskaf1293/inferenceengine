#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
DESIGN_DIR="$REPO_ROOT/physical/experimental/openlane/tiny_aif_5net_3_3_3"
WORK_DIR="${WORK_DIR:-/tmp/ol_tiny_aif_5net_3_3_3_macro_array}"
RUN_TAG="${RUN_TAG:-tiny_aif_5net_3_3_3_macro_array_drt32}"
OPENLANE_ROOT="${OPENLANE_ROOT:-/home/gregoryv/Documents/mortalcomputer/OpenLane}"
PDK_ROOT="${PDK_ROOT:-/home/gregoryv/.ciel}"
PDK="${PDK:-sky130A}"
OPENLANE_IMAGE="${OPENLANE_IMAGE:-ghcr.io/the-openroad-project/openlane:ff5509f65b17bfa4068d5336495ab1718987ff69-amd64}"
ROUTING_CORES="${ROUTING_CORES:-4}"
DRT_OPT_ITERS="${DRT_OPT_ITERS:-32}"

DEFAULT_MACRO_BASENAME="tiny333_parent_powerlean_maxmet4_latest_minap1_pre_sink_ant"
if [[ -n "${PARENT_ARTIFACT_DIR:-}" && -z "${MACRO_PREFIX+x}" ]]; then
  MACRO_PREFIX="$PARENT_ARTIFACT_DIR/$DEFAULT_MACRO_BASENAME"
else
  MACRO_PREFIX="${MACRO_PREFIX:-/tmp/$DEFAULT_MACRO_BASENAME}"
fi
RAW_MACRO_LEF="${MACRO_LEF:-$MACRO_PREFIX.lef}"
MACRO_GDS="${MACRO_GDS:-$MACRO_PREFIX.klayout.gds}"
MACRO_LIB="${MACRO_LIB:-$MACRO_PREFIX.blackbox.lib}"
USE_ROUTE_FACING_LEF="${USE_ROUTE_FACING_LEF:-1}"
ROUTE_FACING_LAYER="${ROUTE_FACING_LAYER:-met3}"
ROUTE_FACING_OBS_LAYERS="${ROUTE_FACING_OBS_LAYERS:-li1,met1,met2}"
ROUTE_FACING_LEF="${ROUTE_FACING_LEF:-$MACRO_PREFIX.route_facing_${ROUTE_FACING_LAYER}.lef}"

for artifact in "$RAW_MACRO_LEF" "$MACRO_GDS"; do
  if [[ ! -f "$artifact" ]]; then
    echo "Missing hardened {3,3,3} macro artifact: $artifact" >&2
    echo "Expected prefix: $MACRO_PREFIX" >&2
    echo "Restore the signed-off parent artifacts or regenerate them with:" >&2
    echo "  OUT_PREFIX=$MACRO_PREFIX DRT_REPAIR_ANTENNAS=1 DRT_REPAIR_REGEN_GUIDES=1 DRT_PREINSERT_SINK_DIODES=1 DRT_ANTENNA_REPAIR_ITERS=6 DRT_ALLOW_REPAIR_ANTENNA_ERROR=1 physical/experimental/openlane/tiny_network_layers_3_3_3/scripts/replay_parent_drt_latest.sh" >&2
    exit 1
  fi
done

BLACKBOX_LIB_OUT="$MACRO_LIB" python3 "$DESIGN_DIR/scripts/make_blackbox_lib.py" >/dev/null

if [[ "$USE_ROUTE_FACING_LEF" == "1" ]]; then
  "$REPO_ROOT/physical/experimental/openlane/tiny_network_layers_3_3_3/scripts/make_route_facing_lef.py" \
    "$RAW_MACRO_LEF" \
    "$ROUTE_FACING_LEF" \
    --inset 250 \
    --obs-layers "$ROUTE_FACING_OBS_LAYERS" \
    --simplify-power-pins \
    --promote-signal-pins "$ROUTE_FACING_LAYER"
  MACRO_LEF="$ROUTE_FACING_LEF"
else
  MACRO_LEF="$RAW_MACRO_LEF"
fi

mkdir -p "$WORK_DIR/src"
cp "$DESIGN_DIR"/src/*.v "$WORK_DIR/src/"
cp "$DESIGN_DIR/macro_placement.cfg" "$WORK_DIR/macro_placement.cfg"
cp "$DESIGN_DIR/pin_order.cfg" "$WORK_DIR/pin_order.cfg"

python3 - "$DESIGN_DIR/config.json.in" "$WORK_DIR/config.json" "$WORK_DIR" "$MACRO_LEF" "$MACRO_GDS" "$MACRO_LIB" "$ROUTING_CORES" "$DRT_OPT_ITERS" <<'PY'
import sys
from pathlib import Path

template, out, work_dir, macro_lef, macro_gds, macro_lib, routing_cores, drt_opt_iters = sys.argv[1:]
text = Path(template).read_text(encoding="ascii")
for key, value in {
    "@WORK_DIR@": work_dir,
    "@MACRO_LEF@": macro_lef,
    "@MACRO_GDS@": macro_gds,
    "@MACRO_LIB@": macro_lib,
    "@ROUTING_CORES@": routing_cores,
    "@DRT_OPT_ITERS@": drt_opt_iters,
}.items():
    text = text.replace(key, value)
Path(out).write_text(text, encoding="ascii")
PY

docker run --rm \
  -v /tmp:/tmp \
  -v "$REPO_ROOT:$REPO_ROOT" \
  -v "$PDK_ROOT:$PDK_ROOT" \
  -v "$OPENLANE_ROOT:/openlane" \
  -e PDK_ROOT="$PDK_ROOT" \
  -e PDK="$PDK" \
  -e PWD="$REPO_ROOT" \
  "$OPENLANE_IMAGE" \
  /openlane/flow.tcl -design "$WORK_DIR" -tag "$RUN_TAG" -overwrite
