# local_neighbor_one_neuron_degree4_none_struct_q4_10

Generated fixed-shape structural local-neighbor Q4.10 PC RTL.

- manifest: `runs/local_neighbor_one_neuron_degree4_topology.json`
- widths: `[4, 1, 4]`
- networks: `1`
- degree: `4`
- logical neurons total: `9`
- active edges per network: `8`
- learn mode: `none`

This bakes the topology into constant-index assignments. It avoids
runtime edge arrays, dynamic `EDGES[...]` selects, and generic
`if (e < EDGE_COUNTS)` loops in the synthesized datapath.

Preserved contract:

- Q4.10 numeric path
- ReLU nonlinearity
- PC prediction/error/back/state update equations
- diagnostic learn mode `none`
- no shared arithmetic/MAC serialization
- final-layer `x_state` exposed as `final_x_flat_q_o`
