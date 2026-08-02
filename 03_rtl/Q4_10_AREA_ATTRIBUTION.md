# Q4.10 Area Attribution

Focused Yosys synthesis was run with:

```sh
python3 02_scripts/tapeout/q4_10_area_attribution.py
```

Output:

```text
runs/synth/q4_10_area_attribution/summary.md
runs/synth/q4_10_area_attribution/summary.json
```

## Focused Synthesis

```text
core_n8_m1:
  cells: 4023
  area: 22805.6224 um^2
  control/mux/glue: 2518 cells
  arithmetic-like: 742 cells
  registers: 465 cells

core_n4_m2:
  cells: 3384
  area: 19852.7904 um^2
  control/mux/glue: 2053 cells
  arithmetic-like: 774 cells
  registers: 296 cells

lite_core_n4_m2:
  cells: 3173
  area: 19478.6816 um^2
  control/mux/glue: 1938 cells
  arithmetic-like: 752 cells
  registers: 220 cells
  vs original: 6.2% fewer cells, 1.9% less area

lite_nosat_core_n4_m2:
  cells: 3041
  area: 18219.9744 um^2
  control/mux/glue: 1884 cells
  arithmetic-like: 712 cells
  registers: 220 cells
  vs original: 10.1% fewer cells, 8.2% less area

fixed_core_n4_m2:
  cells: 3267
  area: 20195.6192 um^2
  control/mux/glue: 1872 cells
  arithmetic-like: 907 cells
  registers: 218 cells
  vs original: 3.5% fewer cells, 1.7% more area

tile_k2_n8_m1:
  cells: 9744
  area: 53428.7424 um^2
  control/mux/glue: 6254 cells
  arithmetic-like: 1691 cells
  registers: 1229 cells
```

## Physical Flow Reference

The antenna-reduced `K=2,N=8,M=1` tile route had:

```text
synth_cell_count: 12895
DiodeCells: 7961
NonPhysCells: 14061
TotalCells: 48412
CoreArea_um^2: 1794858.9120000002
wire_length: 650918
vias: 101640
tritonRoute_violations: 0
pin_antenna_violations: 1
net_antenna_violations: 1
```

The final manual route repair brought antenna to `0/0`, but the physical
cell-count story is unchanged: diode/antenna repair adds a major amount of
physical baggage on top of the synthesized logic.

## Interpretation

The current Q4.10 neuron is not dominated by the fixed-point multiply alone.
The biggest synthesized category is mux/control/glue produced by the generic
FSM, array indexing, saturating arithmetic paths, state/reset paths, and
standard-cell implementation style.

The first lite rewrite removed the x-vector snapshot and some reset/control
baggage. It preserves the original saturated behavior on the focused
`N=4,M=2` smoke test, but only reduces area by about 2%. Making the lite
arithmetic non-saturating gives a larger probe reduction, about 8% area, but
that is not yet a safe drop-in replacement for the full fixed-point PC
dynamics.

The first fixed-shape `N=4,M=2` linear lane also preserves the focused
one-tick behavior, but it does not produce the desired area collapse. It
reduces register and some mux/control count, but explicit per-cycle states
increase arithmetic/control implementation enough that total mapped area is
slightly worse than the generic core.

Practical conclusion:

```text
Further precision trimming alone will not fix scaling.
Small behavioral cleanups alone will not fix scaling.
The next density win needs a more radical physically simple PC lane:
  fixed-shape datapath only where it reduces logic after synthesis
  explicit local weight/state storage structure
  fewer saturating operations or proven bounded arithmetic
  less reset/readback baggage
  hard macro reuse after compaction
```
