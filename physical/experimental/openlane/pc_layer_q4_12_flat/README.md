# Q4.12 Flat PC Layer Experiment

This directory tests a naive whole-layer implementation: generate one
`pc_layer_q4_12_flat_kK_nN_mM` RTL block that instantiates all Q4.12 neurons as
ordinary logic, then let OpenLane synthesize/place/route the whole layer as one
flat physical design.

The goal was to check whether hardening whole layers, instead of individual
neuron macros, reduces the pin/routing tax from exposing per-neuron `x_vec`,
`back_in`, and `back_vec` boundaries.

## K=4,N=8,M=8 ReLU Flat Layer

Command:

```sh
K=4 N=8 M=8 ACT_KIND=1 \
  WORK_DIR=/tmp/ol_pc_layer_q4_12_flat_k4_n8_m8_relu_6000x2600 \
  RUN_TAG=pc_layer_q4_12_flat_k4_n8_m8_relu_6000x2600_drt32 \
  DRT_OPT_ITERS=32 CPUS=2 MEMORY=10g \
  physical/experimental/openlane/pc_layer_q4_12_flat/scripts/run_q4_12_flat_layer.sh
```

Run directory:

```text
/tmp/ol_pc_layer_q4_12_flat_k4_n8_m8_relu_6000x2600/runs/pc_layer_q4_12_flat_k4_n8_m8_relu_6000x2600_drt32
```

Result:

```text
flow failed during detailed routing
```

Key metrics captured before failure:

| Metric | Value |
| --- | ---: |
| Die area | `15.600 mm^2` |
| Die dimensions | `6000 x 2600 um` |
| Synthesized cells | `31084` |
| Total physical components | `1454507` |
| Nets | `36816` |
| Terminals | `1837` |
| OpenDP utilization metric | `1.91` |
| Peak memory metric | `5681 MB` |
| Detailed-route log memory near failure | `10260 MB` |
| Final GDS | none |

The detailed router reached the first optimization iteration and reported
`10%` completion with `0` violations, but memory reached the 10 GB run budget
and the flow exited before route completion. The DRT log also emitted many
`pin not visited, fall back to feedthrough mode` warnings.

Synthesis also emitted warnings that many `back_matrix_kn_q_flat` bits were
used without drivers. Before using this flat generator as a semantic baseline,
the generated/lowered Verilog should be audited or rewritten with explicit
flat-bus neuron ports.

## Interpretation

The naive flat whole-layer experiment is not a routing win.

Compared with the routed hard-macro `K=4,N=8,M=8` layer:

| Implementation | Area | TritonRoute | Final GDS | LEF LVS |
| --- | ---: | ---: | --- | --- |
| Hard neuron macros inside layer | `18.720 mm^2` | `0` | yes | clean |
| Naive flat whole layer | `15.600 mm^2` target | failed | no | no |

Flattening removes the child macro boundaries, but it also exposes all neuron
standard cells, local wires, and filler/detail-route complexity to one huge DRT
problem. The hard-macro version costs area, but it contains the local routing
problem and lets the parent layer route cleanly.

The useful next architecture is not a completely flat layer. It is a structured
layer or cluster macro: reduce the external layer boundary, but keep physical
hierarchy inside the layer so detailed routing does not see every neuron
transistor-sized problem at once.
