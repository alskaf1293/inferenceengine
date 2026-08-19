#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
DESIGN_DIR="$REPO_ROOT/physical/experimental/openlane/tiny_network_layers_3_3_3"
WORK_DIR="${WORK_DIR:-/tmp/ol_pc_serial32_lane_slice}"
DESIGN_NAME="${DESIGN_NAME:-pc_serial32_lane_slice}"
TOP_VERILOG="${TOP_VERILOG:-$DESIGN_NAME.v}"
PIN_ORDER_CFG_SRC="${PIN_ORDER_CFG_SRC:-$DESIGN_DIR/variants/serial32_lane_slice/pin_order.cfg}"

mkdir -p "$WORK_DIR/src"
cp "$DESIGN_DIR/src/$TOP_VERILOG" "$WORK_DIR/src/"
cp "$PIN_ORDER_CFG_SRC" "$WORK_DIR/pin_order.cfg"

python3 - "$DESIGN_DIR/config_lane_slice.json.in" "$WORK_DIR/config.json" "$WORK_DIR" <<'PY'
import os
import sys

template, out, work_dir = sys.argv[1:]
with open(template, "r", encoding="utf-8") as f:
    text = f.read()

replacements = {
    "@DESIGN_NAME@": os.environ.get("DESIGN_NAME", "pc_serial32_lane_slice"),
    "@TOP_VERILOG@": os.environ.get("TOP_VERILOG", "pc_serial32_lane_slice.v"),
    "@WORK_DIR@": work_dir,
    "@DIE_AREA@": os.environ.get("DIE_AREA", "0 0 1200 900"),
    "@CORE_AREA@": os.environ.get("CORE_AREA", "50 50 1150 850"),
    "@FP_CORE_UTIL@": os.environ.get("FP_CORE_UTIL", "20"),
    "@PL_TARGET_DENSITY@": os.environ.get("PL_TARGET_DENSITY", "0.25"),
    "@ROUTING_CORES@": os.environ.get("ROUTING_CORES", "4"),
    "@DRT_OPT_ITERS@": os.environ.get("DRT_OPT_ITERS", "32"),
}
for key, value in replacements.items():
    text = text.replace(key, value)

with open(out, "w", encoding="utf-8") as f:
    f.write(text)
PY

echo "Prepared $WORK_DIR"
