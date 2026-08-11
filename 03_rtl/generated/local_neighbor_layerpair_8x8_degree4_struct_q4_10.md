# local_neighbor_layerpair_8x8_degree4_struct_q4_10

Generated fixed-shape structural local-neighbor Q4.10 PC RTL.

- manifest: `runs/local_neighbor_layerpair_8x8_degree4_topology.json`
- widths: `[8, 8]`
- networks: `1`
- degree: `4`
- logical neurons total: `16`
- active edges per network: `38`

This bakes the topology into constant-index assignments. It avoids
runtime edge arrays, dynamic `EDGES[...]` selects, and generic
`if (e < EDGE_COUNTS)` loops in the synthesized datapath.

Preserved contract:

- Q4.10 numeric path
- ReLU nonlinearity
- PC prediction/error/back/state update equations
- mutable state/weight/bias update path
- no shared arithmetic/MAC serialization
- final-layer `x_state` exposed as `final_x_flat_q_o`
