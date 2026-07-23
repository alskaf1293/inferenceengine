#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

GDS="physical/experimental/openlane/local_artifacts/5net333_2026-07-22/final_bundle_m3pads_antdiodes/canonical_final_signoff/tiny_aif_5net_3_3_3_macro_array.final_signoff.gds"
LOG="klayout_plain_launch.log"

echo "date: $(date)" > "$LOG"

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
  klayout -nc -rx "$GDS" 2>&1 | tee -a "$LOG"
