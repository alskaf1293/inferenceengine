#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
OPENLANE_ROOT="${OPENLANE_ROOT:-/home/gregoryv/Documents/mortalcomputer/OpenLane}"
PDK_ROOT="${PDK_ROOT:-/home/gregoryv/.ciel}"
OPENLANE_IMAGE="${OPENLANE_IMAGE:-ghcr.io/the-openroad-project/openlane:ff5509f65b17bfa4068d5336495ab1718987ff69-amd64}"

DESIGN_NAME="${DESIGN_NAME:-pc_k8_inference_engine5x4_q4_10}"
WORK_DIR="${WORK_DIR:-/tmp/ol_pc_k8_inference_engine5x4_q4_10_core_splitctrl_route}"
RUN_TAG="${RUN_TAG:-pc_k8_inference_engine5x4_q4_10_core_splitctrl_route}"
RUN_DIR="$WORK_DIR/runs/$RUN_TAG"

CHAIN_GDS="${CHAIN_GDS:-/tmp/ol_pc_k8_layer_chain_q4_10_l4_fullsignoff_contract/runs/pc_k8_layer_chain_q4_10_l4_fullsignoff_contract/results/signoff/pc_k8_layer_chain4_q4_10.gds}"
STD_CELL_GDS="${STD_CELL_GDS:-$PDK_ROOT/sky130A/libs.ref/sky130_fd_sc_hd/gds/sky130_fd_sc_hd.gds}"
OUT_DEF="${OUT_DEF:-/tmp/${DESIGN_NAME}.clean.def}"
OUT_LEF="${OUT_LEF:-/tmp/${DESIGN_NAME}.merged.nom.lef}"
OUT_GDS="${OUT_GDS:-/tmp/${DESIGN_NAME}.splitctrl.klayout.gds}"

cp "$RUN_DIR/results/routing/${DESIGN_NAME}.def" "$OUT_DEF"
cp "$RUN_DIR/tmp/merged.nom.lef" "$OUT_LEF"

perl -0pi -e 's/SPECIALNETS\s+2\s+;\n\s+- VGND \( PIN VGND \) \+ USE SIGNAL\n\s+\+ ROUTED ;\n\s+- VPWR \( PIN VPWR \) \+ USE SIGNAL\n\s+\+ ROUTED ;\nEND SPECIALNETS\n/SPECIALNETS 0 ;\nEND SPECIALNETS\n/s' "$OUT_DEF"

docker run --rm \
  -v /tmp:/tmp \
  -v "$REPO_ROOT:$REPO_ROOT" \
  -v "$PDK_ROOT:$PDK_ROOT" \
  -v "$OPENLANE_ROOT:/openlane" \
  "$OPENLANE_IMAGE" \
  python3 /openlane/scripts/klayout/stream_out.py \
    --output "$OUT_GDS" \
    --lyt "$PDK_ROOT/sky130A/libs.tech/klayout/tech/sky130A.lyt" \
    --lym "$PDK_ROOT/sky130A/libs.tech/klayout/tech/sky130A.map" \
    --lyp "$PDK_ROOT/sky130A/libs.tech/klayout/tech/sky130A.lyp" \
    --top "$DESIGN_NAME" \
    --with-gds-file "$STD_CELL_GDS" \
    --with-gds-file "$CHAIN_GDS" \
    --input-lef "$OUT_LEF" \
    "$OUT_DEF"

echo "Wrote $OUT_GDS"
