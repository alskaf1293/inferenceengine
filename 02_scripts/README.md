# Scripts

This folder is the bridge layer between Python artifacts, RTL generation,
RTL verification, and physical flow.

## Main Software Sim

```text
../01_python_rtl/adaptive_aif_sim.py
```

Use this for the fixed-G/adaptive inference-engine software story.

Core modes:

```text
--fit-g-from-ppo
--extract-policy-from-g
--fixed-g-robustness
--fixed-g-robustness --freeze-policy --export-artifact runs/<task>_fixed_g_online_ops/<task>_fixed_g_online_ops.npz
```

## Main Flow

```text
01_python_rtl/adaptive_aif_sim.py or task_artifact.py
  -> .npz artifact
  -> main_flow.py
  -> manifest.py
  -> rtl_gen.py
  -> tb_gen.py
  -> run_test.sh
  -> optional OpenLane/GDS
```

This is the flow to study first. It keeps locality in the artifact/manifest and
uses the same manifest for RTL generation, testbench generation, and OpenLane.

Current large-design physical path:

```text
.npz artifact
  -> role-local RTL
  -> Verilator equivalence
  -> role macros
  -> role-macro parent
  -> GDS
```

Fast verification command:

```sh
python3 01_python_rtl/task_artifact.py --task cartpole
python3 02_scripts/main_flow.py --engine artifact --artifact runs/cartpole_online_ops/cartpole_online_ops.npz --rtl-style sequential
```

Physical command:

```sh
python3 02_scripts/main_flow.py --engine artifact --artifact runs/cartpole_online_ops/cartpole_online_ops.npz --rtl-style sequential --run-openlane
```

Role-macro physical flow for larger fixed-G artifacts:

```sh
python3 02_scripts/main_flow.py --engine artifact --artifact runs/pendulum_fixed_g_h64_online_ops/pendulum_fixed_g_h64_online_ops.npz --rtl-style sequential --prepare-openlane --openlane-hierarchy roles
```

Humanoid parent route fallback:

```sh
python3 02_scripts/main_flow.py --engine artifact --artifact runs/humanoid_fixed_g_h256_online_ops/humanoid_fixed_g_h256_online_ops.npz --rtl-style sequential --reuse-role-macros --run-role-parent --role-local-parent --orfs-direct-droute-parent
```

## Local-Neighbor / Inference-Engine Scripts

```text
../01_python_rtl/task_artifact.py shared task artifact generator
main_flow.py                    main flow driver
manifest.py                     widths/degree or .npz artifact -> local manifest
rtl_gen.py                      local manifest -> sequential local RTL
tb_gen.py                       local manifest -> Python-equivalence testbench
run_test.sh                     compile/run the generated RTL testbench
dpi_casts.cc                    tiny DPI helper used by Verilator tests
```

OpenLane/GDS for the current engine flow is driven directly by
`main_flow.py`.
