# Clustered Q4.10 PC Layer OpenLane Flow

This flow hardens a layer-level wrapper made from multiple `pc_tile_q4_10`
clusters. The first target is the CartPole value layer shape:

```text
K=8,N=4,M=2
CLUSTER_K=2
clusters=4
```

The goal is to avoid the monolithic `K=8` routing knot by keeping each
2-neuron cluster local while the layer boundary remains narrow and addressed.

Run:

```sh
KERNEL=value LAYER=1 CLUSTER_K=2 \
WORK_DIR=/tmp/ol_cartpole_value_l1_clustered_k2_q4_10 \
RUN_TAG=cartpole_value_l1_clustered_k2_q4_10 \
ENABLE_RESIZERS=1 \
RUN_HEURISTIC_DIODE_INSERTION=1 \
physical/experimental/openlane/pc_layer_clustered_q4_10/scripts/run_clustered_q4_10_layer.sh
```

## First Physical Result

Run:

```text
/tmp/ol_cartpole_value_l1_clustered_k2_q4_10_loose/runs/cartpole_value_l1_clustered_k2_q4_10_loose
```

Settings:

```text
DIE_AREA='0 0 3600 1800'
CORE_AREA='180 180 3420 1620'
PL_TARGET_DENSITY=0.12
GRT_ADJUSTMENT=0.20
ENABLE_RESIZERS=1
RUN_HEURISTIC_DIODE_INSERTION=1
```

Result:

```text
RTL smoke: PASS
synth final cells: 42224
synth chip area: 341478.755200 um^2
routing design area after GRT STA: 460847 um^2
global-route antenna pre-count: 51
DRT 0th pass at 60%: 14917 violations
status: stopped, non-recovering DRT congestion pattern
```

Interpretation:

```text
The logical clustered rewrap does not by itself solve the physical routing
wall. After sv2v/Yosys/OpenLane synthesis, the design still behaves like a
large flat standard-cell routing problem. The next scaling step needs true
physical hierarchy: harden the small K=2 cluster as a macro, then assemble
the K=8 layer from macro instances with routed channels between them.
```
