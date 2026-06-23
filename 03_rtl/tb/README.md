# RTL Testbench Layout

`03_rtl/tb` is split by the role each bench plays:

- `aif/`: current Algorithm-1 active-inference proof and smoke benches.
- `online/`: online predictive-coding engine benches used by the CartPole bridge.
- `neuralcomputer/`: older neural-computer, substrate, supervised, and trace benches kept for reference.
- `common/`: shared Verilator/DPI helpers.

Run benches with `02_scripts/run_test.sh` and pass the full testbench path, for example:

```bash
./02_scripts/run_test.sh 03_rtl/tb/aif/tb_aif_scalar_terms.sv tb_aif_scalar_terms
```
