# PC K8 Five-Network Inference Engine Q4.10

Second-level stitching flow for the current inference-engine demo shape:

```text
network0: K8 -> K8 -> K8 -> K8
network1: K8 -> K8 -> K8 -> K8
network2: K8 -> K8 -> K8 -> K8
network3: K8 -> K8 -> K8 -> K8
network4: K8 -> K8 -> K8 -> K8
```

This flow instantiates the already-proven four-layer chain macro
`pc_k8_layer_chain4_q4_10` five times. It does not flatten back down into 20 K8
leaf macros. That keeps the hierarchy useful: future neuron-level and
layer-level optimizations happen inside the chain/layer primitive, then this
engine wrapper reuses the updated macro package.

Boundary modes:

- `BOUNDARY_MODE=core`: hardenable engine-body macro. Use
  `SPLIT_CONTROL_PORTS=1` for the route-clean stitch: each four-layer network
  gets its own `n*_clk`/`n*_rst_n` input, while packet ports stay internal.
- `BOUNDARY_MODE=external`: exposes all five network packet interfaces. This is
  the later chip-wrapper/interface mode and currently stresses top-level pin
  access.

The PC dynamics contract is unchanged:

- each K8 layer remains the packetized Q4.10 PC layer macro;
- each four-layer network runs as the same ordered K8 chain;
- the five networks do not share arithmetic, state, weights, or update logic;
- this wrapper only stitches independent network boundaries into one top-level
  inference-engine shell.

## Generate Only

```sh
NETWORKS=5 \
DRY_RUN=1 \
BOUNDARY_MODE=core \
SPLIT_CONTROL_PORTS=1 \
OMIT_SUPPLY_PORTS=1 \
physical/experimental/openlane/pc_k8_inference_engine_q4_10/scripts/run_openlane.sh
```

## Route-Clean Parent Stitch

This is the current known-good parent routing contract. It instantiates five
`pc_k8_layer_chain4_q4_10` macros and routes only short per-network control
ports into each macro. Do not use one shared parent `clk`/`rst_n` net for this
body macro; that recreates long parent control nets and DRT shorts.

```sh
NETWORKS=5 \
BOUNDARY_MODE=core \
SPLIT_CONTROL_PORTS=1 \
OMIT_SUPPLY_PORTS=1 \
DRT_OPT_ITERS=4 \
CPUS=8 \
MEMORY=24g \
WORK_DIR=/tmp/ol_pc_k8_inference_engine5x4_q4_10_core_splitctrl_route \
RUN_TAG=pc_k8_inference_engine5x4_q4_10_core_splitctrl_route \
physical/experimental/openlane/pc_k8_inference_engine_q4_10/scripts/run_openlane.sh
```

Observed result for
`pc_k8_inference_engine5x4_q4_10_core_splitctrl_route`: DRT completes with
`Number of violations = 0`. KLayout stream-out in the vanilla OpenLane flow can
fail on empty `SPECIALNETS` created by this parent-signal/no-PDN wrapper; use
`scripts/stream_clean_gds.sh` to strip only those empty specialnets and merge the
real `pc_k8_layer_chain4_q4_10.gds`.

`OMIT_SUPPLY_PORTS=1` means parent-signal LVS mode: macro supply pins are kept
out of the parent signal contract, and chip-level macro power hookup remains a
separate final-wrapper integration step.
