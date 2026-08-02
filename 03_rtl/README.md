# RTL Status Notes

## Q4.10 Autonomous PC Tile

`pc_tile_q4_10.sv` is the first separate RTL path for the scalable/local PC tile
architecture. It does not replace `nc_neuralcomputer.sv`,
`nc_neuralcomputer_q4_10.sv`, or the existing hard-macro experiments.

The point of this module is to move the physical boundary up from one exposed
neuron to one local tile:

- `x` state is held in tile-local storage.
- external/backward input lanes are sampled into tile-local storage.
- existing Q4.10 neuron cores run under an autonomous scheduler when
  `enable_i` is asserted.
- per-neuron `back_vec` stays internal to the tile; it is not exported as a
  top-level tile port.
- the tile accumulates the per-neuron backward vectors into local storage for
  later tile-to-tile or layer-local use.
- initial weights are compile-time tile parameters, so a generator can bake in
  trained Q4.10 weights without exposing live weight buses at the tile boundary.

This is not the final dense implementation yet. The current version still
instantiates the existing compact Q4.10 neuron cores, so it proves the new
boundary/scheduler shape before replacing the internals with a more local
tile-native datapath.

Current smoke test:

```sh
./02_scripts/run_test.sh \
  03_rtl/tb/neuralcomputer/tb_pc_tile_q4_10_smoke.sv \
  tb_pc_tile_q4_10_smoke \
  03_rtl/nc_neuralcomputer_q4_10.sv \
  03_rtl/pc_tile_q4_10.sv
```

Expected result:

```text
PASS tb_pc_tile_q4_10_smoke
```

Current autonomous dynamics test:

```sh
./02_scripts/run_test.sh \
  03_rtl/tb/neuralcomputer/tb_pc_tile_q4_10_dynamics.sv \
  tb_pc_tile_q4_10_dynamics \
  03_rtl/nc_neuralcomputer_q4_10.sv \
  03_rtl/pc_tile_q4_10.sv
```

Expected result includes evolving state/action and nonzero internal
`back_vec` storage:

```text
PASS tb_pc_tile_q4_10_dynamics
```

Next implementation step: generate a fixed CartPole-shaped `pc_tile_q4_10`
wrapper with baked Q4.10 weights, then compare its autonomous tick trace against
the Python fixed-point PC equations.

## Generated CartPole Q4.10 Tiles

`02_scripts/tapeout/generate_pc_tile_q4_10.py` emits baked-weight wrappers from
`runs/cartpole_online_ops/cartpole_online_ops.npz`.

Generated value/policy tile wrappers:

- `03_rtl/generated/cartpole_value_l0_tile_q4_10.sv`: `K=2,N=8,M=1`
- `03_rtl/generated/cartpole_value_l1_tile_q4_10.sv`: `K=8,N=4,M=2`
- `03_rtl/generated/cartpole_policy_l0_tile_q4_10.sv`: `K=2,N=8,M=1`
- `03_rtl/generated/cartpole_policy_l1_tile_q4_10.sv`: `K=8,N=4,M=2`

These wrappers bake Q4.10 quantized weights and per-neuron biases into tile
parameters. Runtime ports carry sensory/boundary/clamp lanes and debug taps;
they do not expose live weight buses or per-neuron `back_vec` output buses.

Current generated-tile dynamics test:

```sh
./02_scripts/run_test.sh \
  03_rtl/tb/neuralcomputer/tb_cartpole_value_l0_tile_q4_10.sv \
  tb_cartpole_value_l0_tile_q4_10 \
  03_rtl/nc_neuralcomputer_q4_10.sv \
  03_rtl/pc_tile_q4_10.sv \
  03_rtl/generated/cartpole_value_l0_tile_q4_10.sv
```

Expected result:

```text
PASS tb_cartpole_value_l0_tile_q4_10
```

All four generated value/policy tile wrappers currently pass `sv2v` lowering
and standalone Verilator lint. The next gate is a Python-vs-RTL trace comparison
for the generated tile schedule.

Current `value_l0` Python-vs-RTL trace:

```sh
02_scripts/tapeout/pc_tile_q4_10_trace.py \
  --kernel value \
  --layer 0 \
  --ticks 5 \
  --out-json runs/cartpole_tile_q4_10_trace/value_l0_trace.json
```

The generated trace matches the RTL bench exactly for `action_q`, `x0`, and
internal `backvec0` across five autonomous tile sweeps.

Current `value_l0` physical result:

```text
/tmp/ol_cartpole_value_l0_tile_q4_10/runs/cartpole_value_l0_tile_q4_10_drt16/results/final/gds/cartpole_value_l0_tile_q4_10.gds
```

The OpenLane run completed with `0` TritonRoute violations. See
`physical/experimental/openlane/pc_tile_q4_10/README.md` for metrics and
remaining antenna/electrical cleanup.
