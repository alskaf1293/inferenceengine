# CartPole Silicon Demo Readiness

## Target

- Demo: CartPole chip-in-the-loop controller
- External API: `observation[4] -> action_logits[2]`
- PC/OpenLane shape, bottom-to-top: `2,16,4`
- Physical IO profile: `query-scalar`

## Current Scoreboard

- Gates passing: 7 / 7
- Fraction: 1.00

| Gate | Status | Detail |
| --- | --- | --- |
| `cartpole_kernel_oracle` | pass | PC value kernel matches pcnet oracle |
| `cartpole_rtl_kernel` | pass | CartPole value RTL max abs error 7.04647208e-07 |
| `cartpole_value_batch` | pass | value TD batch pass max_abs_error=8.20470414e-09 |
| `cartpole_policy_batch` | pass | policy AIF batch pass max_abs_error=5.7368033e-08 |
| `shape_flow_source` | pass | generalized OpenLane shape generator present |
| `cartpole_physical_signal_connectivity` | pass | DEF vs post-route Verilog signal mismatches 0 |
| `cartpole_chip_wrapper_value_trace` | pass | chip wrapper value trace pass max_abs_error=0.0 |

## Primary Artifacts

- `kernel_summary`: `runs/pc_kernel_bridge/summary.csv`
- `rtl_kernel_summary`: `runs/pc_kernel_bridge/rtl_summary.csv`
- `batch_trace_summary`: `runs/rtl_runner_batch_trace_summary.csv`
- `cartpole_online_bench`: `03_rtl/tb/online/tb_cartpole_online_value_ops.sv`
- `cartpole_chip_wrapper`: `03_rtl/cartpole_pc_chip_top.sv`
- `cartpole_chip_value_trace`: `runs/cartpole_online_ops/value_ops_chip_compare.json`
- `shape_flow`: `physical/experimental/openlane/pc_network_shape`
- `physical_signal_connectivity`: `runs/cartpole_query_scalar_def_vs_verilog_signal.json`

## Next Build Targets

- Promote HIDDEN=16 CartPole value/policy traces into a fixed golden demo vector set.
- Generate synthesis/OpenLane-compatible Verilog for cartpole_pc_chip_top with CartPole theta baked in.
- Run Python-vs-chip-wrapper-vs-physical-netlist equivalence on the demo vector set.
- Run OpenLane and clear antenna/full signoff policy for the CartPole demo block.
- Build host chip-in-the-loop harness: state in, action logits out, env step, score.
