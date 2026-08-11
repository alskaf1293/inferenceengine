# local_neighbor_8x8x8x8_degree4_n1_seq_q4_10

Generated phase-scheduled local-neighbor Q4.10 PC RTL.

- manifest: `/tmp/local_neighbor_8_8_8_8_degree4_seq_topology.json`
- widths: `[8, 8, 8, 8]`
- networks: `1`
- degree: `4`
- logical neurons total: `32`
- active edges per network: `114`
- learn mode: `full`

This keeps the local-neighbor PC equations and mutable state/weights,
but implements each tick as a sequence of prediction, error, back,
state, bias, and weight-update phases. It intentionally follows the
old Q4.10 core style where one bounded Q4.10 multiply datapath is
selected by FSM state instead of emitting all edge updates in parallel.

Tradeoff:

- much lower arithmetic area pressure than the parallel structural RTL
- more cycles per PC tick
- same top-level physical interface
- same simulation-visible `x_state_q`, `eps_q`, `weight_q`, `bias_q` arrays
