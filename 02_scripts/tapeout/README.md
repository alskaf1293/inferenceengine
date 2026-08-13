# Tapeout Scripts

`02_scripts/tapeout/` holds small command-line gates that bridge the Python
CartPole/PC artifacts into Q4.10 RTL and physical-readiness evidence. Keep this
directory as runnable tooling; long experiment history belongs in `runs/`,
`PROJECT_GUIDE.md`, `CARTPOLE_TAPEOUT_ROADMAP.md`, or the relevant
`physical/experimental/openlane/*/README.md`.

## Current Tools

| Script | Purpose |
| --- | --- |
| `artifact_replay.py` | Replay `runs/cartpole_online_ops/cartpole_online_ops.npz` through explicit numeric modes such as `q4_10`; supports adjacent sparse masks. |
| `fixed_point_sweep.py` | Sweep several Q formats against the CartPole artifact and emit CSV/JSON/Markdown summaries. |
| `fixed_point_dynamics_audit.py` | Audit fixed-point replay drift, clipping, and per-kernel error across one or more artifacts. |
| `generate_pc_tile_q4_10.py` | Generate baked-weight Q4.10 `pc_tile_q4_10` wrappers; use `--cluster-k` for clustered layer wrappers. |
| `generate_pc_layer_clustered_q4_10.py` | Compatibility wrapper for clustered generation; delegates to `generate_pc_tile_q4_10.py --cluster-k`. |
| `pc_tile_q4_10_trace.py` | Produce Python fixed-point traces for generated CartPole tile checks. |
| `q4_10_area_attribution.py` | Run focused Yosys area attribution for Q4.10 neuron/tile variants. |
| `sv2v_yosys.py` | Lower/check SystemVerilog through `sv2v`/Yosys helper logic. |
| `lower_behavior_cartpole.py` | Lower a generated CartPole OpenLane work directory to Verilog-2005. |
| `signoff.py` | Summarize OpenLane/signoff artifacts into compact reports. |

## Canonical Commands

Replay the compact CartPole artifact with Q4.10:

```sh
python3 02_scripts/tapeout/artifact_replay.py \
  --artifact runs/cartpole_online_ops/cartpole_online_ops.npz \
  --kernels value policy \
  --numeric q4_10 \
  --out-json runs/cartpole_artifact_replay_q4_10_dense_check.json \
  --out-md runs/cartpole_artifact_replay_q4_10_dense_check.md \
  --rows-csv runs/cartpole_artifact_replay_q4_10_dense_check_rows.csv
```

Run the local-neighbor degree probe:

```sh
python3 02_scripts/tapeout/artifact_replay.py \
  --artifact runs/cartpole_online_ops/cartpole_online_ops.npz \
  --kernels value policy \
  --numeric q4_10 \
  --sparse-lower-to-upper 4 \
  --sparse-upper-to-lower 4 \
  --out-json runs/cartpole_artifact_replay_q4_10_local4_rerun.json \
  --out-md runs/cartpole_artifact_replay_q4_10_local4_rerun.md \
  --rows-csv runs/cartpole_artifact_replay_q4_10_local4_rerun_rows.csv
```

Generate a baked tile wrapper:

```sh
python3 02_scripts/tapeout/generate_pc_tile_q4_10.py \
  --kernel value \
  --layer 0
```

Generate the clustered value layer:

```sh
python3 02_scripts/tapeout/generate_pc_tile_q4_10.py \
  --kernel value \
  --layer 1 \
  --cluster-k 2
```

Regenerate the value-l0 trace:

```sh
python3 02_scripts/tapeout/pc_tile_q4_10_trace.py \
  --kernel value \
  --layer 0 \
  --ticks 5 \
  --out-json runs/cartpole_tile_q4_10_trace/value_l0_trace.json
```

Run focused Q4.10 area attribution:

```sh
python3 02_scripts/tapeout/q4_10_area_attribution.py
```

## Important Outputs

Retained evidence currently lives in:

```text
runs/cartpole_online_ops/cartpole_online_ops.{npz,csv}
runs/cartpole_online_ops/cartpole_online_trace.csv
runs/cartpole_tile_q4_10_trace/value_l0_trace.json
runs/qformat_validation/
runs/synth/q4_10_area_attribution/summary.{json,md}
runs/cartpole_adjacent_sparse_sweep_rerun.md
runs/two_hidden_sparse_pc_probe.md
```

Generated RTL lands in:

```text
03_rtl/generated_cartpole/
```

The active generated CartPole tile wrappers are:

```text
cartpole_value_l0_tile_q4_10.sv
cartpole_value_l1_tile_q4_10.sv
cartpole_policy_l0_tile_q4_10.sv
cartpole_policy_l1_tile_q4_10.sv
cartpole_value_l1_clustered_k2_q4_10.sv
```

## Verification Position

This folder verifies pieces of the hardware path:

```text
Python artifact
  -> fixed-point replay
  -> generated Q4.10 wrapper
  -> RTL trace/testbench
  -> synthesis/physical summary
```

It does not, by itself, prove final silicon behavior. End-to-end status is
tracked by:

```sh
python3 02_scripts/rtl_sweep.py --suite cartpole-demo-readiness
python3 02_scripts/rtl_sweep.py --suite synth-sanity
```
