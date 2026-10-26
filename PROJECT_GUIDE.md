# Q4.10 predictive-coding hardware

The active hardware is the original Q4.10 neuron recovered from Git revision
`203709398eda3f0aabaa2f3090a8d1bc756979c2`. The AVG hardware implementation has
been removed from the active scripts. The original and lite neuron RTL are
embedded unchanged; this is a restoration of that design, not a new algorithm.

## Four maintained Python files

| File | Purpose |
| --- | --- |
| `scripts/main_flow.py` | Holds the original neuron RTL, emits it, and runs neuron/layer simulations. |
| `scripts/openlane_flow.py` | Wraps a neuron for synthesis, generates physical configuration, and composes hardened neurons into a layer. |
| `scripts/inference_engine.py` | Existing SAC trainer; unchanged and separate from this hardware flow. |
| `scripts/avg_replication.py` | Original authors' AVG runner; unchanged, inactive in this hardware flow. |

Generated Verilog, testbenches, logs and physical outputs belong under `runs/`.
They are build products, not additional maintained source files.

## What the neuron does

Q4.10 uses signed 14-bit values with ten fractional bits: integer 1024 means
1.0, and the range is -8 to 7.9990234375. Each neuron owns its weights, bias,
state and prediction error. Its sequencer computes a prediction, error,
backward contributions, local weight updates and the next state. Arithmetic
and rounding follow the recovered RTL. There is no Adam optimizer here.

The default physical neuron has four inputs and two backward contributions.
`alpha_q` controls local learning and `gamma_q` controls state updates. Inputs,
observed state, learning controls and tick signals enter through hardware pins;
state, backward contributions and completion signals leave through pins.
The physical wrapper starts weights at zero, as in the original flow.

A layer instantiates 2, 4 or 8 copies of the neuron, broadcasts inputs and
control, and exposes individual states and backward matrices. This provides
neuron composition; it is not an AVG policy or a complete autonomous learner.

## Check the restored circuits

Requires Python 3 and Verilator; the Python flow uses only the standard library.

```bash
python3 scripts/main_flow.py test --output runs/q410_neuron_test
python3 scripts/main_flow.py layer-test --neurons 2 --output runs/q410_layer_test
python3 scripts/main_flow.py layer-test --neurons 8 --output runs/q410_layer8_test
```

The neuron test compares lite against original RTL. Layer tests compare each
neuron's state, backward contributions and weights against original reference
neurons over 16 learning ticks. These establish simulation agreement, not
learning performance on an environment or physical signoff.

## Feed OpenLane

Requires `sv2v` on PATH, Docker, and Sky130 under `~/.ciel/sky130A` (or set
`--pdk-root`). The launcher selects the pinned OpenLane 1 image for the host
architecture. Override it with `--image` or `OPENLANE_IMAGE` if needed.

```bash
# Emit RTL, lower SystemVerilog to Verilog, and write config.json.
python3 scripts/openlane_flow.py neuron --output runs/q410_neuron
# Run that prepared design through OpenLane to GDS.
python3 scripts/openlane_flow.py neuron --prepared --output runs/q410_neuron --run
```

OpenLane reads the generated Verilog through `VERILOG_FILES` in `config.json`.
It synthesizes standard cells, places and routes them, then exports physical
views. It does not translate the SAC or AVG Python trainers.

To stop at synthesis, add `--to synthesis` to the run command. Defaults limit
Docker to two CPUs, 4 GB and 900 seconds. Existing run directories are not
overwritten: use a fresh output directory for another attempt.

After a neuron run produces actual final LEF, GDS and Liberty files:

```bash
python3 scripts/openlane_flow.py layer --neurons 2 --neuron-dir runs/q410_neuron --output runs/q410_layer
python3 scripts/openlane_flow.py layer --prepared --output runs/q410_layer --run
```

The parent uses those hardened physical views rather than resynthesizing each
neuron. Missing views stop preparation. Historical GDS files are not bundled
in the repository and must be rebuilt.

## Controls and evidence

Preparation controls: `--n`, `--m`, `--activation` (0 linear, 1 ReLU),
`--variant` (original/lite), `--clock-period-ns` (default 100). Layer controls:
`--neurons` and `--placement` (column/grid). Run controls: `--to`, `--timeout`,
`--cpus`, `--memory`, `--pdk-root`, `--image`. Changing preparation controls
requires a fresh output directory; `--prepared` reuses the existing design.

`audit.json` records simulations and source hashes. `manifest.json` identifies
the prepared design. `attempt.json` records physical execution, while
`flow.log` and the OpenLane reports contain diagnostic and signoff evidence.
The restored exploratory configuration permits several physical violations;
a completed command or exported GDS alone does not establish clean signoff.

See `EXPERIMENT_RESULTS.md` for measured results. Older AVG entries there are
historical records, not the current implementation or supported commands.
