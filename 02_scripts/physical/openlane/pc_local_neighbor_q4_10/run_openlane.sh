#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
OPENLANE_ROOT="${OPENLANE_ROOT:-/home/gregoryv/Documents/mortalcomputer/OpenLane}"
PDK_ROOT="${PDK_ROOT:-/home/gregoryv/.ciel}"
PDK="${PDK:-sky130A}"
OPENLANE_IMAGE="${OPENLANE_IMAGE:-ghcr.io/the-openroad-project/openlane:ff5509f65b17bfa4068d5336495ab1718987ff69-amd64}"

WIDTHS="${WIDTHS:-8,8,8,8}"
LOCAL_DEGREE="${LOCAL_DEGREE:-4}"
NETWORKS="${NETWORKS:-1}"
TOPOLOGY_JSON="${TOPOLOGY_JSON:-}"
ACT_KIND="${ACT_KIND:-1}"
RTL_STYLE="${RTL_STYLE:-generic}"
LEARN_MODE="${LEARN_MODE:-full}"
DESIGN_SHAPE="${WIDTHS//,/_}"
LEARN_SUFFIX="${LEARN_MODE//-/_}"
WORK_DIR="${WORK_DIR:-/tmp/ol_pc_local_neighbor_${DESIGN_SHAPE}_degree${LOCAL_DEGREE}_n${NETWORKS}_${RTL_STYLE}_${LEARN_SUFFIX}_q4_10}"
RUN_TAG="${RUN_TAG:-pc_local_neighbor_${DESIGN_SHAPE}_degree${LOCAL_DEGREE}_n${NETWORKS}_${RTL_STYLE}_${LEARN_SUFFIX}_q4_10_route}"
CPUS="${CPUS:-4}"
MEMORY="${MEMORY:-16g}"
DRY_RUN="${DRY_RUN:-0}"

GEN_ARGS=(
  --work-dir "$WORK_DIR"
  --act-kind "$ACT_KIND"
  --rtl-style "$RTL_STYLE"
  --learn-mode "$LEARN_MODE"
)

if [ -n "$TOPOLOGY_JSON" ]; then
  GEN_ARGS+=(--topology-json "$TOPOLOGY_JSON")
else
  GEN_ARGS+=(--widths "$WIDTHS" --degree "$LOCAL_DEGREE" --networks "$NETWORKS")
fi

if [ -n "${DIE_AREA+x}" ]; then
  GEN_ARGS+=(--die-area "$DIE_AREA")
fi
if [ -n "${CORE_AREA+x}" ]; then
  GEN_ARGS+=(--core-area "$CORE_AREA")
fi
if [ -n "${PL_TARGET_DENSITY+x}" ]; then
  GEN_ARGS+=(--pl-target-density "$PL_TARGET_DENSITY")
fi
if [ -n "${DRT_OPT_ITERS+x}" ]; then
  GEN_ARGS+=(--drt-opt-iters "$DRT_OPT_ITERS")
fi
if [ -n "${ROUTING_CORES+x}" ]; then
  GEN_ARGS+=(--routing-cores "$ROUTING_CORES")
fi
if [ "${RUN_MAGIC:-0}" = "1" ] || [ "${RUN_MAGIC:-false}" = "true" ]; then
  GEN_ARGS+=(--run-magic)
fi
if [ "${RUN_MAGIC_DRC:-0}" = "1" ] || [ "${RUN_MAGIC_DRC:-false}" = "true" ]; then
  GEN_ARGS+=(--run-magic-drc)
fi
if [ "${RUN_LVS:-0}" = "1" ] || [ "${RUN_LVS:-false}" = "true" ]; then
  GEN_ARGS+=(--run-lvs)
fi

"$REPO_ROOT/02_scripts/physical/openlane/pc_local_neighbor_q4_10/generate_openlane.py" "${GEN_ARGS[@]}"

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
