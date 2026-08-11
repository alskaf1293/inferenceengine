# local_neighbor_one_neuron_degree4_seq_q4_10

Generated phase-scheduled local-neighbor Q4.10 PC RTL.

- manifest: `/tmp/local_neighbor_one_neuron_degree4_seq_topology.json`
- widths: `[4, 1, 4]`
- networks: `1`
- degree: `4`
- logical neurons total: `9`
- active edges per network: `8`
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
