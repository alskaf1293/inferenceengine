# RTL Testbench Layout

`03_rtl/tb` is a flat folder for the active Q4.10 benches and shared Verilator
DPI helper. Retired float32 and stale generated-variant benches are kept out of
the active tree.

Run benches with `02_scripts/run_test.sh` and pass the full testbench path, for example:

```bash
./02_scripts/run_test.sh \
  03_rtl/tb/tb_pc_tile_q4_10_smoke.sv \
  tb_pc_tile_q4_10_smoke \
  03_rtl/core/nc_neuralcomputer_q4_10.sv \
  03_rtl/core/nc_neuralcomputer_q4_10_lite.sv \
  03_rtl/core/pc_tile_q4_10.sv
```
