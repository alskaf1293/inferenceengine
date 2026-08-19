#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
OPENLANE_ROOT="${OPENLANE_ROOT:-/home/gregoryv/Documents/mortalcomputer/OpenLane}"
PDK_ROOT="${PDK_ROOT:-/home/gregoryv/.ciel}"
PDK="${PDK:-sky130A}"
OPENLANE_IMAGE="${OPENLANE_IMAGE:-ghcr.io/the-openroad-project/openlane:ff5509f65b17bfa4068d5336495ab1718987ff69-amd64}"
CPUS="${CPUS:-4}"
MEMORY="${MEMORY:-16g}"

DESIGN_NAME="${DESIGN_NAME:-pc_ie_local_neighbor_n5_l4_w32_smoke}"
RUN_TAG="${RUN_TAG:-pc_ie_local_neighbor_n5_l4_w32_macro_route_noant_48g_pdnlight}"
DESIGN_DIR="$REPO_ROOT/physical/experimental/openlane/pc_local_neighbor_pair_chain_q4_10"
RUN_DIR="$DESIGN_DIR/runs/$RUN_TAG"
ARTIFACT_DIR="${ARTIFACT_DIR:-$REPO_ROOT/artifacts/inference_engines/local_neighbor_n5_l4_w32_route}"

TOP_DEF="${TOP_DEF:-$ARTIFACT_DIR/views/final.def}"
MERGED_LEF="${MERGED_LEF:-$RUN_DIR/tmp/merged.nom.lef}"
OUT_GDS="${OUT_GDS:-$ARTIFACT_DIR/views/final.gds}"
REPORT="${REPORT:-$ARTIFACT_DIR/gds_streamout.rpt}"
CHILD_GDS="${CHILD_GDS:-$REPO_ROOT/artifacts/hardened/pc_local_neighbor_2macro_direct_q4_10/views/pc_local_neighbor_2macro_direct_q4_10.gds}"
STD_CELL_GDS="${STD_CELL_GDS:-$PDK_ROOT/$PDK/libs.ref/sky130_fd_sc_hd/gds/sky130_fd_sc_hd.gds}"
KLAYOUT_TECH="${KLAYOUT_TECH:-$PDK_ROOT/$PDK/libs.tech/klayout/tech/$PDK.lyt}"
KLAYOUT_MAP="${KLAYOUT_MAP:-$PDK_ROOT/$PDK/libs.tech/klayout/tech/$PDK.map}"
KLAYOUT_PROPS="${KLAYOUT_PROPS:-$PDK_ROOT/$PDK/libs.tech/klayout/tech/$PDK.lyp}"

mkdir -p "$(dirname "$OUT_GDS")"
mkdir -p "$(dirname "$REPORT")"

docker run --rm \
  --name "ol_stream_${RUN_TAG}_$$" \
  --user "$(id -u):$(id -g)" \
  --memory "$MEMORY" \
  --cpus "$CPUS" \
  -v /tmp:/tmp \
  -v "$REPO_ROOT:$REPO_ROOT" \
  -v "$PDK_ROOT:$PDK_ROOT" \
  -v "$OPENLANE_ROOT:/openlane" \
  -e PWD="$REPO_ROOT" \
  "$OPENLANE_IMAGE" \
  python3 /openlane/scripts/klayout/stream_out.py \
    --output "$OUT_GDS" \
    --lyt "$KLAYOUT_TECH" \
    --lym "$KLAYOUT_MAP" \
    --lyp "$KLAYOUT_PROPS" \
    --top "$DESIGN_NAME" \
    --with-gds-file "$STD_CELL_GDS" \
    --with-gds-file "$CHILD_GDS" \
    --input-lef "$MERGED_LEF" \
    "$TOP_DEF" | tee "$REPORT"
