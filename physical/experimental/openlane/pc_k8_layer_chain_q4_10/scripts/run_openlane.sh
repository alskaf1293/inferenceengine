#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
OPENLANE_ROOT="${OPENLANE_ROOT:-/home/gregoryv/Documents/mortalcomputer/OpenLane}"
PDK_ROOT="${PDK_ROOT:-/home/gregoryv/.ciel}"
PDK="${PDK:-sky130A}"
OPENLANE_IMAGE="${OPENLANE_IMAGE:-ghcr.io/the-openroad-project/openlane:ff5509f65b17bfa4068d5336495ab1718987ff69-amd64}"

LAYERS="${LAYERS:-4}"
NETWORKS="${NETWORKS:-1}"
WORK_DIR="${WORK_DIR:-/tmp/ol_pc_k8_layer_chain_q4_10_n${NETWORKS}_l${LAYERS}}"
RUN_TAG="${RUN_TAG:-pc_k8_layer_chain_q4_10_n${NETWORKS}_l${LAYERS}_routeonly}"
CPUS="${CPUS:-2}"
MEMORY="${MEMORY:-16g}"
DRY_RUN="${DRY_RUN:-0}"
INCLUDE_MACRO_GDS="${INCLUDE_MACRO_GDS:-0}"
PARENT_LEF_MODE="${PARENT_LEF_MODE:-synthetic}"

MACRO_RUN="${MACRO_RUN:-/tmp/ol_pc_layer_q4_10_hardlane_k8_n8_m8_linear_packetio16_grid4_realn8m8/runs/pc_layer_q4_10_hardlane_k8_n8_m8_linear_packetio16_grid4_realn8m8_drt24}"

GEN_ARGS=(
  --work-dir "$WORK_DIR"
  --layers "$LAYERS"
  --networks "$NETWORKS"
  --macro-run "$MACRO_RUN"
  --parent-lef-mode "$PARENT_LEF_MODE"
)

if [ -n "${DESIGN_NAME+x}" ]; then
  GEN_ARGS+=(--design-name "$DESIGN_NAME")
fi
if [ -n "${MACRO_LEF+x}" ]; then
  GEN_ARGS+=(--macro-lef "$MACRO_LEF")
fi
if [ -n "${MACRO_GDS+x}" ]; then
  GEN_ARGS+=(--macro-gds "$MACRO_GDS")
fi
if [ -n "${MACRO_LIB+x}" ]; then
  GEN_ARGS+=(--macro-lib "$MACRO_LIB")
fi
if [ -n "${MARGIN_X+x}" ]; then
  GEN_ARGS+=(--margin-x "$MARGIN_X")
fi
if [ -n "${MARGIN_Y+x}" ]; then
  GEN_ARGS+=(--margin-y "$MARGIN_Y")
fi
if [ -n "${SPACING_X+x}" ]; then
  GEN_ARGS+=(--spacing-x "$SPACING_X")
fi
if [ -n "${SPACING_Y+x}" ]; then
  GEN_ARGS+=(--spacing-y "$SPACING_Y")
fi
if [ -n "${TOP_MARGIN+x}" ]; then
  GEN_ARGS+=(--top-margin "$TOP_MARGIN")
fi
if [ -n "${RIGHT_MARGIN+x}" ]; then
  GEN_ARGS+=(--right-margin "$RIGHT_MARGIN")
fi
if [ -n "${CORE_MARGIN+x}" ]; then
  GEN_ARGS+=(--core-margin "$CORE_MARGIN")
fi
if [ -n "${DRT_OPT_ITERS+x}" ]; then
  GEN_ARGS+=(--drt-opt-iters "$DRT_OPT_ITERS")
fi
if [ -n "${PIN_LAYER+x}" ]; then
  GEN_ARGS+=(--pin-layer "$PIN_LAYER")
fi
if [ -n "${PARENT_VPWR_NET+x}" ]; then
  GEN_ARGS+=(--parent-vpwr-net "$PARENT_VPWR_NET")
fi
if [ -n "${PARENT_VGND_NET+x}" ]; then
  GEN_ARGS+=(--parent-vgnd-net "$PARENT_VGND_NET")
fi
if [ -n "${PARENT_POWER_MODE+x}" ]; then
  GEN_ARGS+=(--parent-power-mode "$PARENT_POWER_MODE")
fi
if [ "${OMIT_SUPPLY_PORTS:-0}" = "1" ] || [ "${OMIT_SUPPLY_PORTS:-false}" = "true" ]; then
  GEN_ARGS+=(--omit-supply-ports)
fi
if [ "${INCLUDE_MACRO_GDS,,}" = "1" ] || [ "${INCLUDE_MACRO_GDS,,}" = "true" ]; then
  GEN_ARGS+=(--include-macro-gds)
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

"$REPO_ROOT/physical/experimental/openlane/pc_k8_layer_chain_q4_10/scripts/generate_layer_chain.py" "${GEN_ARGS[@]}"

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
  if [ -n "${DESIGN_NAME+x}" ]; then
    DESIGN_FOR_LVS="$DESIGN_NAME"
  elif [ "$NETWORKS" = "1" ]; then
    DESIGN_FOR_LVS="pc_k8_layer_chain${LAYERS}_q4_10"
  else
    DESIGN_FOR_LVS="pc_k8_network_array${NETWORKS}x${LAYERS}_q4_10"
  fi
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
