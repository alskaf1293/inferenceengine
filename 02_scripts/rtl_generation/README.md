# RTL Generation Scripts

This folder is the canonical home for scripts that generate reusable RTL,
topology manifests, and RTL equivalence testbenches.

The important local-neighbor flow is:

```text
generate_local_neighbor_topology.py
  -> runs/*_topology.json
  -> generate_local_neighbor_rtl.py
  -> 03_rtl/generated_local_neighbor/*.sv
  -> generate_local_neighbor_equiv_tb.py
  -> 03_rtl/tb/*_equiv.sv
```

Physical OpenLane folders may call these scripts, but the scripts themselves
belong here because their primary output is RTL/testbench source, not GDS.

## Scripts

| Script | Purpose |
| --- | --- |
| `generate_local_neighbor_topology.py` | Create the local-neighbor graph manifest used as the source of truth. |
| `generate_local_neighbor_rtl.py` | Generate the default local-neighbor Q4.10 RTL from a topology manifest. |
| `generate_local_neighbor_structural_rtl.py` | Generate the structural local-neighbor RTL variant. |
| `generate_local_neighbor_sequential_rtl.py` | Generate the sequential local-neighbor RTL variant. |
| `generate_local_neighbor_equiv_tb.py` | Generate Python-reference SystemVerilog equivalence testbenches. |
