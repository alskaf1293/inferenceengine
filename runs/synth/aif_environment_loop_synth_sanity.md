# AIF Environment Loop Synthesis Sanity

Top: `aif_environment_loop_top`
Parameters: `HIDDEN=4`, `MAX_K=8`

Verilator lint: **PASS**
sv2v conversion: **PASS**
Yosys check/stat: **FAIL rc=-15**

Logs:
- `runs/synth/aif_environment_loop_verilator_lint.log`
- `runs/synth/aif_environment_loop_sv2v.log`
- `runs/synth/aif_environment_loop_sv2v.v`
- `runs/synth/aif_environment_loop_yosys.log`
