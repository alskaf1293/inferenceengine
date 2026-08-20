# Scripts

This folder is the bridge layer between Python artifacts, RTL generation,
RTL verification, and physical flow.

CartPole:

```text
generate_pc_tile_q4_10.py       .npz weights -> generated CartPole RTL wrappers
pc_tile_q4_10_trace.py          .npz weights -> expected Q4.10 tile trace
cartpole_fixed_point_check.py   optional fixed-point artifact checks
```

Generic local-neighbor / inference-engine RTL:

```text
local_neighbor_rtl.py
local_neighbor_verify.py
```

RTL test runner:

```text
run_test.sh
check_env.sh
rtl_sweep.py
```

Physical helpers:

```text
sv2v_yosys.py
q4_10_area_attribution.py
```

OpenLane design flows stay nested under:

```text
physical/openlane/
```
