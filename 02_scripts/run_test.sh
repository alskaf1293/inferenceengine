#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C
export LANG=C

TB="${1:?usage: ./02_scripts/run_test.sh <testbench.sv> <top_module> [verilator args...] -- [sim args...]}"
TOP="${2:?usage: ./02_scripts/run_test.sh <testbench.sv> <top_module> [verilator args...] -- [sim args...]}"
shift 2

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

need_cmd() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "ERROR: required command '$1' not found."
    return 1
  fi
}

missing=0
need_cmd bash || missing=1
need_cmd verilator || missing=1
need_cmd g++ || missing=1

if [[ "$missing" -ne 0 ]]; then
  echo
  echo "Install requirements:"
  echo "  Ubuntu/Debian: sudo apt update && sudo apt install -y verilator g++ make bash"
  echo "  macOS: brew install verilator"
  exit 1
fi

echo "Environment OK"
verilator --version
g++ --version | head -n 1

cd "$ROOT"

if [[ "$TB" = /* ]]; then
  TB_PATH="$TB"
else
  TB_PATH="$ROOT/$TB"
fi

MDIR="${VERILATOR_MDIR:-obj_dir}"
if [[ "$MDIR" = /* ]]; then
  MDIR_PATH="$MDIR"
else
  MDIR_PATH="$ROOT/$MDIR"
fi
mkdir -p "$MDIR_PATH"
BIN="$MDIR_PATH/V${TOP}"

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

DPI="$ROOT/02_scripts/dpi_casts.cc"

if [[ "${VERILATOR_REUSE_BINARY:-0}" != "1" || ! -x "$BIN" ]]; then
  verilator "${COMMON_FLAGS[@]}" \
    "${VERILATOR_EXTRA[@]}" \
    "$TB_PATH" \
    --top-module "$TOP" \
    --exe "$DPI"
fi

"$BIN" "${SIM_EXTRA[@]}"
