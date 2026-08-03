#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C
export LANG=C

TB="${1:?usage: ./02_scripts/run_test.sh 03_rtl/tb/<test>.sv <top_module> [verilator args...] -- [sim args...]}"
TOP="${2:?usage: ./02_scripts/run_test.sh 03_rtl/tb/<test>.sv <top_module> [verilator args...] -- [sim args...]}"
shift 2

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
"$ROOT/02_scripts/neuralcomputer/check_env.sh"
cd "$ROOT"

MDIR="${VERILATOR_MDIR:-obj_dir}"
if [[ "$MDIR" = /* ]]; then
  MDIR_PATH="$MDIR"
else
  MDIR_PATH="$ROOT/$MDIR"
fi
mkdir -p "$MDIR_PATH"
BIN="$MDIR_PATH/V${TOP}"
TOP_MK="$MDIR_PATH/V${TOP}.mk"
OLD_DPI="$ROOT/03_rtl/tb/dpi_casts.cc"

if [[ -f "$TOP_MK" ]] && grep -q "$OLD_DPI" "$TOP_MK"; then
  rm -f "$MDIR_PATH"/V"${TOP}"*
fi
if [[ -f "$MDIR_PATH/dpi_casts.d" ]] && grep -q "$OLD_DPI" "$MDIR_PATH/dpi_casts.d"; then
  rm -f "$MDIR_PATH/dpi_casts.o" "$MDIR_PATH/dpi_casts.d"
fi

VERILATOR_EXTRA=()
SIM_EXTRA=()
SEEN_SEP=0

for arg in "$@"; do
  if [[ "$arg" == "--" ]]; then
    SEEN_SEP=1
    continue
  fi

  if [[ "$SEEN_SEP" -eq 0 ]]; then
    VERILATOR_EXTRA+=("$arg")
  else
    SIM_EXTRA+=("$arg")
  fi
done

COMMON_FLAGS=(
  -sv --binary --timing
  -Wno-fatal
  -Wno-TIMESCALEMOD -Wno-WIDTHTRUNC -Wno-WIDTHEXPAND -Wno-DECLFILENAME
  -Wno-GENUNNAMED -Wno-VARHIDDEN -Wno-PROCASSINIT -Wno-UNUSEDSIGNAL
  -Wno-UNOPTFLAT -Wno-UNSIGNED -Wno-UNDRIVEN -Wno-LATCH -Wno-WIDTHCONCAT
  --Mdir "$MDIR_PATH"
)

if [[ -n "${VERILATOR_BUILD_JOBS:-}" ]]; then
  COMMON_FLAGS+=(--build-jobs "$VERILATOR_BUILD_JOBS")
fi

if [[ -n "${VERILATOR_VERILATE_JOBS:-}" ]]; then
  COMMON_FLAGS+=(--verilate-jobs "$VERILATOR_VERILATE_JOBS")
fi

if [[ -n "${VERILATOR_THREADS:-}" ]]; then
  COMMON_FLAGS+=(--threads "$VERILATOR_THREADS")
fi

if [[ -n "${VERILATOR_OUTPUT_SPLIT:-}" ]]; then
  COMMON_FLAGS+=(--output-split "$VERILATOR_OUTPUT_SPLIT")
fi

if [[ -n "${VERILATOR_OUTPUT_SPLIT_CFUNCS:-}" ]]; then
  COMMON_FLAGS+=(--output-split-cfuncs "$VERILATOR_OUTPUT_SPLIT_CFUNCS")
fi

DPI="$ROOT/03_rtl/tb/common/dpi_casts.cc"

if [[ "${VERILATOR_REUSE_BINARY:-0}" != "1" || ! -x "$BIN" ]]; then
  verilator "${COMMON_FLAGS[@]}" \
    "${VERILATOR_EXTRA[@]}" \
    "$ROOT/$TB" \
    --top-module "$TOP" \
    --exe "$DPI"
fi

"$BIN" "${SIM_EXTRA[@]}"
