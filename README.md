# Inference Engine

This repository is organized around a Python-to-RTL inference-engine path:
high-level TD3/AIF and predictive-coding dynamics in Python, bridge scripts that
turn those dynamics into checks and sweeps, and lower-level SystemVerilog that is
verified against Python trace oracles.

## Repository Structure

```text
01_python_rtl/     Python reference dynamics and experiment runners
02_scripts/        Bridge scripts, sweep harnesses, and RTL/Python checkers
03_rtl/            SystemVerilog RTL, testbenches, and generated RTL packages
HardFloat/         Berkeley HardFloat dependency used by the RTL
DeepActiveInference/
                   Upstream/reference Julia Deep Active Inference code
python_runs/       Python experiment outputs
runs/              RTL and bridge sweep outputs
```

## Main Directories

### `01_python_rtl/`

This is the Python side of the project. It contains the active CartPole
Millidge bridge, online PC engine reference, and predictive-coding network
oracle used by the RTL checkers.

Important files:

- `run_cartpole_millidge.py`: CartPole Millidge-style BP/PC runner.
- `pc_network.py`: Python predictive-coding network reference.
- `online_pc_engine.py`: Hardware-shaped streaming PC engine API backed by `PCNetNLayer`.
- `neuralcomputer/`: Legacy Python testbench reproductions kept with the Python reference code.

CartPole's PC value kernel can be checked against the online substrate with:

```bash
python3 01_python_rtl/run_cartpole_millidge.py online-check
python3 01_python_rtl/run_cartpole_millidge.py online
python3 01_python_rtl/run_cartpole_millidge.py online --export-op-artifact runs/cartpole_online_ops/cartpole_online_ops.npz --export-op-csv runs/cartpole_online_ops/cartpole_online_ops.csv
python3 02_scripts/check_rtl_trace.py --kind cartpole-online-ops --artifact runs/cartpole_online_ops/cartpole_online_ops.npz
python3 02_scripts/rtl_sweep.py --suite cartpole-online-value --generate
python3 01_python_rtl/run_cartpole_millidge.py hybrid --value-backend pc --pc-value-substrate online --pc-optimizer online
python3 01_python_rtl/run_cartpole_millidge.py hybrid --value-backend pc --policy-backend pc --pc-value-substrate online --pc-policy-substrate online --pc-optimizer online
```

The `online` command is the hardware-facing CartPole loop: each environment
step runs policy query ticks, emits an action, computes immediate value/policy
targets, runs PC learn ticks, and repeats. It does not use replay memory,
history batches, target networks, or episode-end learning.

Run the first RTL online operation-sequence check with:

```bash
python3 02_scripts/rtl_sweep.py --suite online-engine
```

### `02_scripts/`

This is the bridge layer. These scripts connect Python dynamics to RTL
verification, run experiment sweeps, and compare RTL traces against Python
oracles.

Important files:

- `check_rtl_trace.py`: Compares RTL trace CSVs against Python reference logic.
- `rtl_sweep.py`: Runs RTL testbench sweeps and calls the trace checker.
- `run_test.sh`: Compiles and runs a SystemVerilog testbench with Verilator.
- `cartpole_bridge.py`: CartPole bridge diagnostics and alignment reports.
- `neuralcomputer/`: Legacy neural-computer scripts kept for reference.

### `03_rtl/`

This is the hardware implementation side. It contains the SystemVerilog RTL,
testbenches, DPI helper, and theta initialization package generator.

Important files:

- `nc_neuralcomputer.sv`: Main predictive-coding RTL implementation.
- `activation_relu32.sv`, `hf_mac32.sv`, `fp_add32_hf.sv`: Floating-point RTL support modules.
- `includes/theta_init_pkg.sv`: Generated theta initialization package.
- `gen_theta_init_pkg.py`: Generator for `includes/theta_init_pkg.sv`.
- `tb/`: SystemVerilog testbenches and `dpi_casts.cc`.
- `synth_pcnet_256_top.sv`: Synthesis/elaboration top for the 256-wide PC network.

## Quick Checks

Run lightweight Python syntax checks:

```bash
PYTHONPYCACHEPREFIX=/private/tmp/inferenceengine_pycache \
python3 -m py_compile 01_python_rtl/*.py 02_scripts/*.py 02_scripts/neuralcomputer/*.py 03_rtl/gen_theta_init_pkg.py
```

Check the theta package against the Python RNG recipe:

```bash
python3 02_scripts/check_rtl_trace.py --kind theta-init
```

Run a small RTL smoke test and compare the trace against Python:

```bash
./02_scripts/run_test.sh 03_rtl/tb/tb_neuron_tick_trace.sv tb_neuron_tick_trace -- +CSV=/private/tmp/neuron_tick_trace.csv
python3 02_scripts/check_rtl_trace.py --kind neuron-tick --csv /private/tmp/neuron_tick_trace.csv
```

Run the legacy neural-computer Verilator tests:

```bash
./02_scripts/neuralcomputer/test_all.sh
```

## Requirements

The RTL simulation path requires:

- Verilator 5.x
- A C++ compiler such as `g++` or `clang++`
- Bash
- Python 3 with the Python packages used by the selected runner/checker

Gymnasium, PyTorch, and plotting dependencies are only needed for the
corresponding Python experiments and sweeps.

## Typical Flow

1. Prototype or run the TD3/AIF or predictive-coding dynamics in `01_python_rtl/`.
2. Use `02_scripts/` to generate sweeps, traces, or bridge diagnostics.
3. Compile and run `03_rtl/tb/*.sv` testbenches through `02_scripts/run_test.sh`.
4. Use `02_scripts/check_rtl_trace.py` to compare RTL CSV traces against Python oracles.

The core RTL-faithfulness claim is established at the trace/checker level:
SystemVerilog testbenches emit deterministic traces, and Python checkers
recompute the expected predictive-coding update behavior.

## HardFloat

Floating-point operations use Berkeley HardFloat, included under:

```text
HardFloat/source/
```

No separate HardFloat download is needed.

## Troubleshooting

If shell scripts are not executable:

```bash
chmod +x 02_scripts/*.sh 02_scripts/neuralcomputer/*.sh
```

If Verilator is missing:

```bash
verilator --version
```

On macOS:

```bash
brew install verilator
```

On Ubuntu/Debian:

```bash
sudo apt update
sudo apt install -y verilator g++ make bash
```
