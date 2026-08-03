# RTL Testbench Layout

`03_rtl/tb` is split by the role each bench plays:

- `aif/`: retired float32 Algorithm-1 benches removed from the active tree.
- `online/`: retired float32 online-engine benches removed from the active tree.
- `neuralcomputer/`: active Q4.10 tile benches plus older substrate,
  supervised, and trace benches kept for reference.
- `common/`: shared Verilator/DPI helpers.

Run benches with `02_scripts/run_test.sh` and pass the full testbench path, for example:

```bash
./02_scripts/run_test.sh \
  03_rtl/tb/neuralcomputer/tb_pc_tile_q4_10_smoke.sv \
  tb_pc_tile_q4_10_smoke \
  03_rtl/nc_neuralcomputer_q4_10.sv \
  03_rtl/nc_neuralcomputer_q4_10_lite.sv \
  03_rtl/pc_tile_q4_10.sv
```
