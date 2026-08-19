# OpenLane Physical Scripts

This folder contains the runnable scripts for the physical implementation
experiments under `physical/experimental/openlane/`.

Keep this split:

```text
02_scripts/physical/openlane/
  commands, generators, repair helpers, renderers, signoff helpers

physical/experimental/openlane/
  OpenLane design collateral: configs, source wrappers, macro placements,
  pin orders, READMEs, signoff notes, and retained physical artifacts
```

Design-specific scripts stay grouped by design name. For example:

```text
02_scripts/physical/openlane/pc_neuron_q4_10/
02_scripts/physical/openlane/pc_tile_q4_10/
02_scripts/physical/openlane/pc_local_neighbor_q4_10/
```
