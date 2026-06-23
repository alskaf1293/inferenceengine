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

PY="${PY:-python3}"
if [[ ! -f "$ROOT/03_rtl/includes/theta_init_pkg.sv" ]]; then
  "$PY" "$ROOT/03_rtl/gen_theta_init_pkg.py"
fi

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
  -I"$ROOT/HardFloat/source" -I"$ROOT/HardFloat/source/8086-SSE"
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

COMMON_SRCS=(
  "$ROOT/HardFloat/source/HardFloat_primitives.v"
  "$ROOT/HardFloat/source/HardFloat_consts.vi"
  "$ROOT/HardFloat/source/HardFloat_localFuncs.vi"
  "$ROOT/HardFloat/source/HardFloat_rawFN.v"
  "$ROOT/HardFloat/source/addRecFN.v"
  "$ROOT/HardFloat/source/compareRecFN.v"
  "$ROOT/HardFloat/source/divSqrtRecFN_small.v"
  "$ROOT/HardFloat/source/fNToRecFN.v"
  "$ROOT/HardFloat/source/iNToRecFN.v"
  "$ROOT/HardFloat/source/isSigNaNRecFN.v"
  "$ROOT/HardFloat/source/mulAddRecFN.v"
  "$ROOT/HardFloat/source/mulRecFN.v"
  "$ROOT/HardFloat/source/recFNToFN.v"
  "$ROOT/HardFloat/source/recFNToIN.v"
  "$ROOT/HardFloat/source/recFNToRecFN.v"
  "$ROOT/HardFloat/source/8086-SSE/HardFloat_specialize.v"

  "$ROOT/03_rtl/hf_mac32.sv"
  "$ROOT/03_rtl/activation_relu32.sv"
  "$ROOT/03_rtl/nc_neuralcomputer.sv"
  "$ROOT/03_rtl/online_pc_engine_top.sv"
  "$ROOT/03_rtl/aif_engine_top.sv"
  "$ROOT/03_rtl/aif_scalar_terms.sv"
  "$ROOT/03_rtl/aif_algorithm1_step_top.sv"
  "$ROOT/03_rtl/aif_environment_loop_top.sv"
)

DPI="$ROOT/03_rtl/tb/common/dpi_casts.cc"

if [[ "${VERILATOR_REUSE_BINARY:-0}" != "1" || ! -x "$BIN" ]]; then
  verilator "${COMMON_FLAGS[@]}" \
    "${VERILATOR_EXTRA[@]}" \
    "${COMMON_SRCS[@]}" \
    "$ROOT/$TB" \
    --top-module "$TOP" \
    --exe "$DPI"
fi

"$BIN" "${SIM_EXTRA[@]}"
