#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

GDS="physical/experimental/openlane/local_artifacts/5net333_2026-07-22/final_bundle_m3pads_antdiodes/canonical_final_signoff/tiny_aif_5net_3_3_3_macro_array.final_signoff.gds"
LYP="sky130_quick_layers.lyp"
LOG="klayout_launch.log"

{
  echo "date: $(date)"
  echo "pwd: $PWD"
  echo "display: ${DISPLAY:-unset}"
  echo "gds: $GDS"
} > "$LOG"

DISPLAY_NUM="${DISPLAY:-:1}"
DISPLAY_NUM="${DISPLAY_NUM%%.*}"
DISPLAY_NUM="${DISPLAY_NUM#:}"

if [[ ! -S /tmp/.X11-unix/X${DISPLAY_NUM} ]]; then
  echo "Warning: could not find X11 socket for DISPLAY=${DISPLAY:-unset}" | tee -a "$LOG"
fi

exec docker run --rm \
  --memory 16g \
  --cpus 4 \
  -e DISPLAY="${DISPLAY:-:1}" \
  -e QT_X11_NO_MITSHM=1 \
  -e XAUTHORITY=/tmp/.docker.xauth \
  -v /tmp/.X11-unix:/tmp/.X11-unix:rw \
  -v "${XAUTHORITY:-$HOME/.Xauthority}:/tmp/.docker.xauth:ro" \
  -v "$PWD:/work" \
  -w /work \
  efabless/openlane:latest \
  klayout -nc -rx -l "$LYP" "$GDS" 2>&1 | tee -a "$LOG"
