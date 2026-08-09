#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
OPENLANE_ROOT="${OPENLANE_ROOT:-/home/gregoryv/Documents/mortalcomputer/OpenLane}"
PDK_ROOT="${PDK_ROOT:-/home/gregoryv/.ciel}"
PDK="${PDK:-sky130A}"
OPENLANE_IMAGE="${OPENLANE_IMAGE:-ghcr.io/the-openroad-project/openlane:ff5509f65b17bfa4068d5336495ab1718987ff69-amd64}"

NETWORKS="${NETWORKS:-5}"
BOUNDARY_MODE="${BOUNDARY_MODE:-external}"
WORK_DIR="${WORK_DIR:-/tmp/ol_pc_k8_inference_engine${NETWORKS}x4_q4_10}"
RUN_TAG="${RUN_TAG:-pc_k8_inference_engine${NETWORKS}x4_q4_10_route}"
CPUS="${CPUS:-2}"
MEMORY="${MEMORY:-16g}"
DRY_RUN="${DRY_RUN:-0}"

GEN_ARGS=(
  --work-dir "$WORK_DIR"
  --networks "$NETWORKS"
  --boundary-mode "$BOUNDARY_MODE"
)

if [ -n "${DESIGN_NAME+x}" ]; then
  GEN_ARGS+=(--design-name "$DESIGN_NAME")
fi
if [ -n "${CHAIN_RUN+x}" ]; then
  GEN_ARGS+=(--chain-run "$CHAIN_RUN")
fi
if [ -n "${CHAIN_LEF+x}" ]; then
  GEN_ARGS+=(--chain-lef "$CHAIN_LEF")
fi
if [ -n "${CHAIN_GDS+x}" ]; then
  GEN_ARGS+=(--chain-gds "$CHAIN_GDS")
fi
if [ -n "${MARGIN_X+x}" ]; then
  GEN_ARGS+=(--margin-x "$MARGIN_X")
fi
if [ -n "${MARGIN_Y+x}" ]; then
  GEN_ARGS+=(--margin-y "$MARGIN_Y")
fi
if [ -n "${SPACING_Y+x}" ]; then
  GEN_ARGS+=(--spacing-y "$SPACING_Y")
fi
if [ -n "${RIGHT_MARGIN+x}" ]; then
  GEN_ARGS+=(--right-margin "$RIGHT_MARGIN")
fi
if [ -n "${TOP_MARGIN+x}" ]; then
  GEN_ARGS+=(--top-margin "$TOP_MARGIN")
fi
if [ -n "${CORE_MARGIN+x}" ]; then
  GEN_ARGS+=(--core-margin "$CORE_MARGIN")
fi
if [ -n "${PIN_LAYER+x}" ]; then
  GEN_ARGS+=(--pin-layer "$PIN_LAYER")
fi
if [ -n "${DRT_OPT_ITERS+x}" ]; then
  GEN_ARGS+=(--drt-opt-iters "$DRT_OPT_ITERS")
fi
if [ -n "${PARENT_VPWR_NET+x}" ]; then
  GEN_ARGS+=(--parent-vpwr-net "$PARENT_VPWR_NET")
fi
if [ -n "${PARENT_VGND_NET+x}" ]; then
  GEN_ARGS+=(--parent-vgnd-net "$PARENT_VGND_NET")
fi
if [ "${OMIT_SUPPLY_PORTS:-0}" = "1" ] || [ "${OMIT_SUPPLY_PORTS:-false}" = "true" ]; then
  GEN_ARGS+=(--omit-supply-ports)
fi
if [ "${OMIT_TOP_SUPPLY_PORTS:-0}" = "1" ] || [ "${OMIT_TOP_SUPPLY_PORTS:-false}" = "true" ]; then
  GEN_ARGS+=(--omit-top-supply-ports)
fi
if [ "${SPLIT_CONTROL_PORTS:-0}" = "1" ] || [ "${SPLIT_CONTROL_PORTS:-false}" = "true" ]; then
  GEN_ARGS+=(--split-control-ports)
fi
if [ "${INCLUDE_CHAIN_GDS:-0}" = "1" ] || [ "${INCLUDE_CHAIN_GDS:-false}" = "true" ]; then
  GEN_ARGS+=(--include-chain-gds)
fi
if [ "${RUN_LVS:-0}" = "1" ] || [ "${RUN_LVS:-false}" = "true" ]; then
  GEN_ARGS+=(--run-lvs)
fi
if [ "${RUN_MAGIC:-0}" = "1" ] || [ "${RUN_MAGIC:-false}" = "true" ]; then
  GEN_ARGS+=(--run-magic)
fi
if [ "${RUN_MAGIC_DRC:-0}" = "1" ] || [ "${RUN_MAGIC_DRC:-false}" = "true" ]; then
  GEN_ARGS+=(--run-magic-drc)
fi

"$REPO_ROOT/physical/experimental/openlane/pc_k8_inference_engine_q4_10/scripts/generate_inference_engine.py" "${GEN_ARGS[@]}"

if [ "$DRY_RUN" = "1" ] || [ "${DRY_RUN,,}" = "true" ]; then
  echo "DRY_RUN=1 set; generated $WORK_DIR and skipped OpenLane."
  exit 0
fi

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

if [ "${RUN_PARENT_SIGNAL_LVS:-0}" = "1" ] || [ "${RUN_PARENT_SIGNAL_LVS:-false}" = "true" ]; then
  DESIGN_FOR_LVS="${DESIGN_NAME:-pc_k8_inference_engine${NETWORKS}x4_q4_10}"
  docker run --rm \
    --name "ol_${RUN_TAG}_parent_signal_lvs_$$" \
    -v /tmp:/tmp \
    -v "$REPO_ROOT:$REPO_ROOT" \
    -v "$PDK_ROOT:$PDK_ROOT" \
    -w "$REPO_ROOT" \
    "$OPENLANE_IMAGE" \
    python3 \
      physical/experimental/openlane/pc_k8_layer_chain_q4_10/scripts/run_parent_signal_lvs.py \
      --run-dir "$WORK_DIR/runs/$RUN_TAG" \
      --design "$DESIGN_FOR_LVS"
fi
