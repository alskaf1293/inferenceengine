#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

# ----------------------------------------------------------------------
# Q4.10 fixed-point tile tests
# ----------------------------------------------------------------------
"$ROOT/02_scripts/run_test.sh" \
  03_rtl/tb/neuralcomputer/tb_pc_tile_q4_10_smoke.sv \
  tb_pc_tile_q4_10_smoke \
  03_rtl/core/nc_neuralcomputer_q4_10.sv \
  03_rtl/core/nc_neuralcomputer_q4_10_lite.sv \
  03_rtl/core/pc_tile_q4_10.sv

"$ROOT/02_scripts/run_test.sh" \
  03_rtl/tb/neuralcomputer/tb_pc_tile_q4_10_dynamics.sv \
  tb_pc_tile_q4_10_dynamics \
  03_rtl/core/nc_neuralcomputer_q4_10.sv \
  03_rtl/core/nc_neuralcomputer_q4_10_lite.sv \
  03_rtl/core/pc_tile_q4_10.sv

echo
echo "All Q4.10 fixed-point tile tests passed."
