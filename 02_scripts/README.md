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
01_python_rtl/task_artifact.py
  -> Python .npz artifact
  -> manifest.py
  -> rtl_gen.py --rtl-style sequential
  -> tb_gen.py
  -> run_test.sh
  -> optional OpenLane/GDS
```

This is the flow to study first. It keeps locality in the network description
and uses the same manifest for RTL generation, testbench generation, and the
OpenLane target.

Fast verification command:

```sh
python3 01_python_rtl/task_artifact.py --task cartpole
python3 02_scripts/main_flow.py --engine artifact --artifact runs/cartpole_online_ops/cartpole_online_ops.npz --rtl-style sequential
```

Task artifact command:

```sh
python3 01_python_rtl/task_artifact.py --task cartpole
python3 01_python_rtl/task_artifact.py --task pendulum
python3 01_python_rtl/task_artifact.py --task all --solve
python3 01_python_rtl/task_artifact.py --task all
python3 02_scripts/main_flow.py --engine artifact --artifact runs/pendulum_online_ops/pendulum_online_ops.npz --rtl-style sequential
```

Physical command:

```sh
python3 02_scripts/main_flow.py --engine artifact --artifact runs/cartpole_online_ops/cartpole_online_ops.npz --rtl-style sequential --run-openlane
```

Hierarchical physical prep for larger fixed-G artifacts:

```sh
python3 02_scripts/main_flow.py --engine artifact --artifact runs/pendulum_fixed_g_h64_online_ops/pendulum_fixed_g_h64_online_ops.npz --rtl-style sequential --prepare-openlane --openlane-hierarchy roles
```

Emit artifact-derived K8 tile RTL for larger fixed-G artifacts:

```sh
python3 02_scripts/main_flow.py --engine artifact --artifact runs/pendulum_fixed_g_h64_online_ops/pendulum_fixed_g_h64_online_ops.npz --rtl-style sequential --skip-verilator --emit-tile-rtl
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
