# local_neighbor_k8_chain4_degree4_n1_q4_10

Generated nonlinear local-neighbor Q4.10 PC tick RTL.

- manifest: `runs/local_neighbor_k8_chain4_degree4_n1_topology.json`
- widths: `[8, 8, 8, 8]`
- networks: `1`
- degree: `4`
- logical neurons total: `32`
- active edges per network: `114`
- possible edges per network: `192`

This module fixes the graph contract for the local-neighbor branch
and implements one Q4.10 PC tick over that graph.
It does not replace the current routed K8-chain baseline.

Preserved contract:

- Q4.10 numeric path
- nonlinear local-neighbor PC tick logic over generated edges
- mutable state/weight/bias update path
- independent network state and edge weights
- no shared arithmetic/MAC serialization
- no exported debug/trace ports; testbenches use hierarchical reads
- final-layer `x_state` exposed as `final_x_flat_q_o` for the physical boundary
