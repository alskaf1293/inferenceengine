# BF16 Stream Layer K2 N8 M1 Comparison

Experiment date: 2026-07-31

## Target

Compare the first bounded-stream BF16 PC layer macro against the previous
full-interface fixed-theta BF16 layer macro for the same CartPole shape:

- `K=2`
- `N=8`
- `M=1`
- ReLU local activation
- fixed zero theta preset at the macro boundary

## Stream Run

Prepared and launched with:

```sh
STREAM_ADAPTER=1 K=2 N=8 M=1 \
  WORK_DIR=/tmp/ol_pc_layer_bf16_stream_k2_n8_m1 \
  RUN_TAG=pc_layer_bf16_stream_k2_n8_m1_drt16 \
  CPUS=2 MEMORY=16g \
  physical/experimental/openlane/pc_layer_bf16/scripts/run_bf16_layer.sh
```

Run directory:

```text
/tmp/ol_pc_layer_bf16_stream_k2_n8_m1/runs/pc_layer_bf16_stream_k2_n8_m1_drt16
```

The first attempted stream run was stopped because the generic adapter path was
being elaborated through default `N=256/M=256` parameters. The generator now
emits a concrete `pc_layer_bf16_stream_k2_n8_m1_adapter_concrete` module so the
retained hierarchy uses the intended `K=2,N=8,M=1` layer.

## Results

| Metric | Previous full-interface fixed layer | Stream-adapter layer |
| --- | ---: | ---: |
| Macro boundary bits, including power pins | `1547` | `203` |
| Boundary reduction | n/a | `86.9%` |
| Synthesis cells | `27181` | `28957` |
| Synthesis area | `222046.710400 um^2` | `251085.811200 um^2` |
| Area delta | n/a | `+13.1%` |
| DRT terminals | not recorded in README | `203` |
| DRT nets | not recorded in README | `29827` |
| DRT components | not recorded in README | `497934` |
| TritonRoute result | `0` violations | stopped during pin access |

## Interpretation

The bounded stream interface does what it was supposed to do at the macro
boundary: it cuts the full-interface layer from roughly `1547` boundary bits to
`203` bits. This is the right direction for parent-level composition.

The standalone stream layer is not automatically better as a physical macro.
It adds adapter FSM/register logic and synthesized larger than the previous
full-interface fixed layer. More importantly, detailed route reached pin access
with a very large internal physical complexity count and did not advance in the
time budget used for this probe.

Conclusion: streaming fixes the parent interface scaling problem, but the BF16
layer internals still need physical compaction. The next useful physical target
is not another wider top-level bus experiment; it is a compact/hardened BF16
neuron or layer implementation that preserves the same stream contract.
