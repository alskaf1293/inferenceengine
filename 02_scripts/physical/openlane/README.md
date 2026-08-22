# OpenLane Physical Scripts

This folder contains runnable OpenLane scripts.

Main physical flow:

```text
Python .npz artifact
  -> local topology manifest
  -> generated local-neighbor RTL
  -> 02_scripts/physical/openlane/pc_local_neighbor_q4_10/
  -> GDS
```

Current design directories:

```text
pc_local_neighbor_q4_10/          main local-neighbor RTL-to-GDS flow
pc_tile_q4_10/                    older dense CartPole tile baseline
```

Study `pc_local_neighbor_q4_10/` first.
