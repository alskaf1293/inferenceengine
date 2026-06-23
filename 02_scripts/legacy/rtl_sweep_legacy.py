#!/usr/bin/env python3
"""Consolidated RTL sweep runners.

Each suite below is ordinary Python code adapted from the former exp_rtl_* scripts.
Use --suite to select the sweep; remaining arguments are passed to that suite.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
import struct
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import gymnasium as gym
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "01_python_rtl"))
from run_cartpole_millidge import (
    ACTION_SIZE as CARTPOLE_ACTION_SIZE,
    STATE_SIZE as CARTPOLE_STATE_SIZE,
    BPPolicyModel,
    BPValueModel,
    PCValueModel,
    _run_command as run_cartpole_command,
)
from online_pc_engine import OnlinePCEngine, OnlinePCOp

PY = os.environ.get('PY', sys.executable)
ACT_ID = {'linear': 0, 'relu': 1, 'tanh': 2, 'sigmoid': 3}


def rel(path: Path) -> str:
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    return str(path.relative_to(ROOT))


def run_cmd(cmd: list[str], env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    if env is None:
        env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    env.setdefault("VECLIB_MAXIMUM_THREADS", "1")
    env.setdefault("NUMEXPR_NUM_THREADS", "1")
    result = subprocess.run(cmd, cwd=ROOT, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if result.returncode != 0:
        if result.stdout:
            print(result.stdout, end='')
        raise subprocess.CalledProcessError(result.returncode, cmd, output=result.stdout)
    return result


def parse_max_abs(output: str) -> str:
    for line in output.splitlines():
        if line.startswith('rows='):
            return line.split('max_abs_error=', 1)[1].split()[0]
    return ''


def parse_error_stats(output: str) -> tuple[str, str]:
    for line in output.splitlines():
        if line.startswith("rows="):
            return (
                line.split("max_abs_error=", 1)[1].split()[0],
                line.split("mean_abs_error=", 1)[1].split()[0],
            )
    return ("", "")


def final_mse(csv_path: Path) -> str:
    with csv_path.open(newline='') as f:
        rows = list(csv.DictReader(f))
    return rows[-1]['mse'] if rows else ''


def read_curve(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open(newline='') as f:
        return list(csv.DictReader(f))


def write_summary(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f'Saved summary: {rel(path)}')


def cached_verilator_env(name: str) -> dict[str, str]:
    env = os.environ.copy()
    env['VERILATOR_MDIR'] = f'obj_dir/{name}'
    env['VERILATOR_REUSE_BINARY'] = '1'
    env.setdefault('VERILATOR_BUILD_JOBS', '1')
    env.setdefault('VERILATOR_VERILATE_JOBS', '1')
    (ROOT / env['VERILATOR_MDIR']).mkdir(parents=True, exist_ok=True)
    return env


def select_named_cases(cases, selected_csv: str):
    selected = [name.strip() for name in selected_csv.split(',') if name.strip()]
    case_by_name = {case.name: case for case in cases}
    unknown = sorted(set(selected) - set(case_by_name))
    if unknown:
        raise ValueError(f'unknown cases: {unknown}')
    return [case_by_name[name] for name in selected]


def reset_env(env, seed: int | None = None):
    out = env.reset(seed=seed) if seed is not None else env.reset()
    return out[0] if isinstance(out, tuple) else out


def step_env(env, action):
    out = env.step(action)
    if len(out) == 5:
        obs, reward, terminated, truncated, info = out
        return (obs, reward, bool(terminated or truncated), info)
    obs, reward, done, info = out
    return (obs, reward, bool(done), info)


def cartpole_target_logits(values: np.ndarray, smoothing: float = 0.02, clip: float = 5.0) -> np.ndarray:
    greedy = int(np.argmax(values))
    probs = np.full(CARTPOLE_ACTION_SIZE, smoothing / max(1, CARTPOLE_ACTION_SIZE - 1), dtype=np.float64)
    probs[greedy] = 1.0 - smoothing
    logits = np.log(np.clip(probs, 1e-06, 1.0))
    logits -= np.mean(logits)
    return np.clip(logits, -clip, clip)


def collect_cartpole_context(seed: int, n_transitions: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device('cpu')
    value_model = BPValueModel(hidden=16, lr=0.001, discount=0.99, seed=seed, device=device)
    policy_model = BPPolicyModel(hidden=16, lr=0.001, seed=seed + 1, device=device)
    env = gym.make('CartPole-v1')
    try:
        env.action_space.seed(seed)
    except AttributeError:
        pass
    obs = np.asarray(reset_env(env, seed), dtype=np.float64)
    memory = []
    history_states = []
    while len(memory) < n_transitions:
        history_states.append(obs.copy())
        action = policy_model.sample_action(obs)
        next_obs, reward, done, _ = step_env(env, action)
        memory.append((obs.astype(np.float64), int(action), float(reward), np.asarray(next_obs, dtype=np.float64), bool(done)))
        obs = np.asarray(reset_env(env, seed + len(memory)) if done else next_obs, dtype=np.float64)
    env.close()
    return (memory, np.asarray(history_states, dtype=np.float32), value_model, policy_model)


def run_supervised_grid_trace(case, out_dir: Path, summary_extra: dict[str, object] | None = None) -> dict[str, object]:
    csv_path = out_dir / f'{case.name}.csv'
    dims = [f'-GK0={case.k0}', f'-GK1={case.k1}', f'-GK2={case.k2}', f'-GNUM_SAMPLES={case.samples}']
    knobs = [f'+EPOCHS={case.epochs}', f'+INFER_TICKS={case.infer_ticks}', f'+LEARN_TICKS={case.learn_ticks}', f'+EVAL_TICKS={case.eval_ticks}', f'+ALPHA={case.alpha}', f'+GAMMA={case.gamma}']
    check_dims = ['--k0', str(case.k0), '--k1', str(case.k1), '--k2', str(case.k2), '--samples', str(case.samples)]
    check_knobs = ['--epochs', str(case.epochs), '--infer-ticks', str(case.infer_ticks), '--learn-ticks', str(case.learn_ticks), '--eval-ticks', str(case.eval_ticks), '--alpha', str(case.alpha), '--gamma', str(case.gamma), '--tol', str(case.tol)]
    run_cmd(['./02_scripts/run_test.sh', '03_rtl/tb/neuralcomputer/tb_supervised_grid_trace.sv', 'tb_supervised_grid_trace', *dims, '--', f'+CSV={csv_path}', *knobs])
    max_abs = parse_max_abs(run_cmd([PY, '02_scripts/legacy/check_rtl_trace_legacy.py', '--kind', 'supervised-grid', '--csv', str(csv_path), *check_dims, *check_knobs]).stdout)
    row = {
        'case': case.name,
        'k0': case.k0,
        'k1': case.k1,
        'k2': case.k2,
        'samples': case.samples,
        'epochs': case.epochs,
        'infer_ticks': case.infer_ticks,
        'learn_ticks': case.learn_ticks,
        'eval_ticks': case.eval_ticks,
        'alpha': case.alpha,
        'gamma': case.gamma,
        'max_abs_error': max_abs,
        'final_mse': final_mse(csv_path),
        'status': 'pass',
        'csv': rel(csv_path),
    }
    if summary_extra:
        row.update(summary_extra)
    print(f"PASS {case.name} max_abs_error={max_abs} final_mse={row['final_mse']}")
    return row


def run_supervised_file_trace(case, data_path: Path, out_dir: Path, sequence: bool = False) -> dict[str, object]:
    csv_path = out_dir / f'{case.name}.csv'
    base_dims = [f'-GK0={case.k0}', f'-GK1={case.k1}', f'-GK2={case.k2}']
    check_base = ['--k0', str(case.k0), '--k1', str(case.k1), '--k2', str(case.k2)]
    knobs = [f'+INFER_TICKS={case.infer_ticks}', f'+LEARN_TICKS={case.learn_ticks}', f'+EVAL_TICKS={case.eval_ticks}', f'+ALPHA={case.alpha}', f'+GAMMA={case.gamma}']
    check_knobs = ['--infer-ticks', str(case.infer_ticks), '--learn-ticks', str(case.learn_ticks), '--eval-ticks', str(case.eval_ticks), '--alpha', str(case.alpha), '--gamma', str(case.gamma), '--tol', str(case.tol)]
    if sequence:
        tb = '03_rtl/tb/neuralcomputer/tb_supervised_sequence_file_trace.sv'
        top = 'tb_supervised_sequence_file_trace'
        generics = [*base_dims, f'-GUPDATES={case.updates}', f'-GSAMPLES_PER_UPDATE={case.samples_per_update}']
        check_dims = ['--updates', str(case.updates), '--samples-per-update', str(case.samples_per_update)]
        check_kind = 'supervised-sequence'
        epoch_knob = []
    else:
        tb = '03_rtl/tb/neuralcomputer/tb_supervised_file_trace.sv'
        top = 'tb_supervised_file_trace'
        generics = [*base_dims, f'-GNUM_SAMPLES={case.samples}']
        check_dims = ['--samples', str(case.samples), '--epochs', str(case.epochs)]
        check_kind = 'supervised-file'
        epoch_knob = [f'+EPOCHS={case.epochs}']
    run_cmd(['./02_scripts/run_test.sh', tb, top, *generics, '--', f'+DATA={data_path}', f'+CSV={csv_path}', *epoch_knob, *knobs])
    max_abs = parse_max_abs(run_cmd([PY, '02_scripts/legacy/check_rtl_trace_legacy.py', '--kind', check_kind, '--csv', str(csv_path), '--data', str(data_path), *check_base, *check_dims, *check_knobs]).stdout)
    curve = read_curve(csv_path)
    if sequence:
        row = {
            'case': case.name,
            'kind': case.kind,
            'k0': case.k0,
            'k1': case.k1,
            'k2': case.k2,
            'updates': case.updates,
            'samples_per_update': case.samples_per_update,
            'infer_ticks': case.infer_ticks,
            'learn_ticks': case.learn_ticks,
            'eval_ticks': case.eval_ticks,
            'alpha': case.alpha,
            'gamma': case.gamma,
            'max_abs_error': max_abs,
            'final_update': curve[-1]['update'] if curve else '',
            'final_mse': curve[-1]['mse'] if curve else '',
            'status': 'pass',
            'data': rel(data_path),
            'csv': rel(csv_path),
        }
    else:
        row = {
            'case': case.name,
            'kind': case.kind,
            'k0': case.k0,
            'k1': case.k1,
            'k2': case.k2,
            'samples': case.samples,
            'epochs': case.epochs,
            'infer_ticks': case.infer_ticks,
            'learn_ticks': case.learn_ticks,
            'eval_ticks': case.eval_ticks,
            'alpha': case.alpha,
            'gamma': case.gamma,
            'max_abs_error': max_abs,
            'final_mse': curve[-1]['mse'] if curve else '',
            'status': 'pass',
            'data': rel(data_path),
            'csv': rel(csv_path),
        }
    print(f"PASS {case.name} max_abs_error={max_abs} final_mse={row['final_mse']}")
    return row


# Primitive
# Source: 02_scripts/exp_rtl_primitive_sweep.py
# Run a small RTL/Python primitive dynamics sweep.

@dataclass(frozen=True)
class primitive_Case:
    name: str
    act: str
    act_id: int
    x_set: bool = False
    clamp_hard: bool = False
    tol: float = 5e-06
primitive_CASES = [primitive_Case('linear_free', 'linear', 0), primitive_Case('linear_soft_xset', 'linear', 0, x_set=True), primitive_Case('linear_hard_xset', 'linear', 0, x_set=True, clamp_hard=True), primitive_Case('relu_free', 'relu', 1), primitive_Case('relu_soft_xset', 'relu', 1, x_set=True), primitive_Case('relu_hard_xset', 'relu', 1, x_set=True, clamp_hard=True)]

def primitive_main() -> None:
    out_dir = ROOT / 'runs' / 'rtl_primitive_sweep'
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = ROOT / 'runs' / 'rtl_primitive_sweep_summary.csv'
    rows = []
    for case in primitive_CASES:
        csv_path = out_dir / f'{case.name}.csv'
        verilator_args = ['./02_scripts/run_test.sh', '03_rtl/tb/neuralcomputer/tb_neuron_tick_trace.sv', 'tb_neuron_tick_trace', f'-GACT_ID={case.act_id}', f'-GCLAMP_HARD_PARAM={(1 if case.clamp_hard else 0)}', '--', f'+CSV={csv_path}']
        if case.x_set:
            verilator_args.append('+XSET=1')
        run_cmd(verilator_args)
        check_args = [PY, '02_scripts/legacy/check_rtl_trace_legacy.py', '--kind', 'neuron-tick', '--csv', str(csv_path), '--act', case.act, '--tol', str(case.tol)]
        if case.x_set:
            check_args.append('--x-set')
        if case.clamp_hard:
            check_args.append('--clamp-hard')
        max_abs = parse_max_abs(run_cmd(check_args).stdout)
        rows.append({'case': case.name, 'act': case.act, 'x_set': int(case.x_set), 'clamp_hard': int(case.clamp_hard), 'tol': case.tol, 'max_abs_error': max_abs, 'status': 'pass', 'csv': rel(csv_path)})
        print(f'PASS {case.name} max_abs_error={max_abs}')
    write_summary(summary_path, rows)

# Contract
# Source: 02_scripts/exp_rtl_contract_sweep.py
# Composable RTL contract sweep for large fan-in/fan-out primitives.
@dataclass(frozen=True)
class contract_Case:
    name: str
    n: int
    m: int
    act: str = 'linear'
    x_set: bool = False
    clamp_hard: bool = False
contract_CASES = [contract_Case('fanin_64', 64, 1), contract_Case('fanin_128', 128, 1), contract_Case('fanin_256', 256, 1), contract_Case('backflow_64', 1, 64), contract_Case('backflow_128', 1, 128), contract_Case('backflow_256', 1, 256), contract_Case('balanced_64', 64, 64), contract_Case('relu_fanin_256', 256, 1, act='relu')]
def contract_run_case(case: contract_Case, out_dir: Path, tol: float, reuse_existing: bool) -> dict[str, object]:
    csv_path = out_dir / f'{case.name}.csv'
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    env = cached_verilator_env(f'contract_{case.name}')
    if not (reuse_existing and csv_path.exists()):
        args = ['./02_scripts/run_test.sh', '03_rtl/tb/neuralcomputer/tb_neuron_contract_trace.sv', 'tb_neuron_contract_trace', f'-GN={case.n}', f'-GM={case.m}', f'-GACT_ID={ACT_ID[case.act]}', f'-GCLAMP_HARD_PARAM={(1 if case.clamp_hard else 0)}', '--', f'+CSV={csv_path}']
        if case.x_set:
            args.append('+XSET=1')
        run_cmd(args, env=env)
    check = [PY, '02_scripts/legacy/check_rtl_trace_legacy.py', '--kind', 'neuron-contract', '--csv', str(csv_path), '--n', str(case.n), '--m', str(case.m), '--act', case.act, '--tol', str(tol)]
    if case.x_set:
        check.append('--x-set')
    if case.clamp_hard:
        check.append('--clamp-hard')
    max_abs = parse_max_abs(run_cmd(check).stdout)
    print(f'PASS {case.name} max_abs_error={max_abs}', flush=True)
    return {'case': case.name, 'n': case.n, 'm': case.m, 'act': case.act, 'x_set': int(case.x_set), 'clamp_hard': int(case.clamp_hard), 'max_abs_error': max_abs, 'tol': tol, 'csv': rel(csv_path), 'status': 'pass'}

def contract_main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--cases', default=','.join((case.name for case in contract_CASES)))
    parser.add_argument('--tol', type=float, default=1e-05)
    parser.add_argument('--reuse-existing', action='store_true')
    args = parser.parse_args()
    out_dir = ROOT / 'runs' / 'rtl_contract_sweep'
    rows = [contract_run_case(case, out_dir, args.tol, args.reuse_existing) for case in select_named_cases(contract_CASES, args.cases)]
    write_summary(ROOT / 'runs' / 'rtl_contract_sweep_summary.csv', rows)

# Layer Contract
# Source: 02_scripts/exp_rtl_layer_contract_sweep.py
# Composable RTL contract sweep for pc_layer tiles.
@dataclass(frozen=True)
class layer_contract_Case:
    name: str
    k: int
    n: int
    m: int
    act: str = 'linear'
layer_contract_CASES = [layer_contract_Case('tile_k2_fanin_256', 2, 256, 1), layer_contract_Case('tile_k4_fanin_256', 4, 256, 1), layer_contract_Case('tile_k8_fanin_256', 8, 256, 1), layer_contract_Case('tile_k2_backflow_256', 2, 1, 256), layer_contract_Case('tile_k4_backflow_256', 4, 1, 256), layer_contract_Case('tile_k4_balanced_64', 4, 64, 64), layer_contract_Case('tile_k4_relu_fanin_256', 4, 256, 1, act='relu')]

def layer_contract_run_case(case: layer_contract_Case, out_dir: Path, tol: float, reuse_existing: bool) -> dict[str, object]:
    csv_path = out_dir / f'{case.name}.csv'
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    env = cached_verilator_env(f'layer_contract_{case.name}')
    if not (reuse_existing and csv_path.exists()):
        run_cmd(['./02_scripts/run_test.sh', '03_rtl/tb/neuralcomputer/tb_layer_contract_trace.sv', 'tb_layer_contract_trace', f'-GK={case.k}', f'-GN={case.n}', f'-GM={case.m}', f'-GACT_ID={ACT_ID[case.act]}', '--', f'+CSV={csv_path}'], env=env)
    max_abs = parse_max_abs(run_cmd([PY, '02_scripts/legacy/check_rtl_trace_legacy.py', '--kind', 'layer-contract', '--csv', str(csv_path), '--k', str(case.k), '--n', str(case.n), '--m', str(case.m), '--act', case.act, '--tol', str(tol)]).stdout)
    print(f'PASS {case.name} max_abs_error={max_abs}', flush=True)
    return {'case': case.name, 'k': case.k, 'n': case.n, 'm': case.m, 'act': case.act, 'max_abs_error': max_abs, 'tol': tol, 'csv': rel(csv_path), 'status': 'pass'}

def layer_contract_main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--cases', default=','.join((case.name for case in layer_contract_CASES)))
    parser.add_argument('--tol', type=float, default=1e-05)
    parser.add_argument('--reuse-existing', action='store_true')
    args = parser.parse_args()
    out_dir = ROOT / 'runs' / 'rtl_layer_contract_sweep'
    rows = [layer_contract_run_case(case, out_dir, args.tol, args.reuse_existing) for case in select_named_cases(layer_contract_CASES, args.cases)]
    write_summary(ROOT / 'runs' / 'rtl_layer_contract_sweep_summary.csv', rows)

# Network
# Source: 02_scripts/exp_rtl_network_trace_sweep.py
# Sweep deterministic RTL pc_network_nlayer traces against PCNetNLayer.
@dataclass(frozen=True)
class network_Case:
    name: str
    act_lut: tuple[str, str, str]
    alpha: float
    gamma: float
    tol: float = 5e-06
network_CASES = [network_Case('lin_relu_lin_a005_g010', ('linear', 'relu', 'linear'), 0.05, 0.1), network_Case('lin_relu_lin_a002_g005', ('linear', 'relu', 'linear'), 0.02, 0.05), network_Case('lin_relu_lin_a010_g020', ('linear', 'relu', 'linear'), 0.1, 0.2), network_Case('lin_lin_lin_a005_g010', ('linear', 'linear', 'linear'), 0.05, 0.1), network_Case('relu_relu_lin_a005_g010', ('relu', 'relu', 'linear'), 0.05, 0.1)]

def network_main() -> None:
    out_dir = ROOT / 'runs' / 'rtl_network_trace_sweep'
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = ROOT / 'runs' / 'rtl_network_trace_sweep_summary.csv'
    rows = []
    for case in network_CASES:
        csv_path = out_dir / f'{case.name}.csv'
        act0, act1, act2 = case.act_lut
        run_cmd(['./02_scripts/run_test.sh', '03_rtl/tb/neuralcomputer/tb_network_tick_trace.sv', 'tb_network_tick_trace', f'-GACT0_ID={ACT_ID[act0]}', f'-GACT1_ID={ACT_ID[act1]}', f'-GACT2_ID={ACT_ID[act2]}', '--', f'+CSV={csv_path}', f'+ALPHA={case.alpha}', f'+GAMMA={case.gamma}'])
        max_abs = parse_max_abs(run_cmd([PY, '02_scripts/legacy/check_rtl_trace_legacy.py', '--kind', 'network-tick', '--csv', str(csv_path), '--tol', str(case.tol), '--act-lut', *case.act_lut, '--alpha', str(case.alpha), '--gamma', str(case.gamma)]).stdout)
        rows.append({'case': case.name, 'act_lut': '/'.join(case.act_lut), 'alpha': case.alpha, 'gamma': case.gamma, 'tol': case.tol, 'max_abs_error': max_abs, 'status': 'pass', 'csv': rel(csv_path)})
        print(f'PASS {case.name} max_abs_error={max_abs}')
    write_summary(summary_path, rows)

# Supervised Fixed
# Source: 02_scripts/exp_rtl_supervised_fixed_sweep.py
# Sweep fixed-dataset supervised RTL learning curves against PCNetNLayer.
@dataclass(frozen=True)
class supervised_fixed_Case:
    name: str
    epochs: int
    infer_ticks: int
    learn_ticks: int
    eval_ticks: int
    alpha: float
    gamma: float
    tol: float = 5e-05
supervised_fixed_CASES = [supervised_fixed_Case('base_e3_i10_l2_v20_a005_g010', 3, 10, 2, 20, 0.05, 0.1), supervised_fixed_Case('short_e3_i5_l1_v10_a002_g005', 3, 5, 1, 10, 0.02, 0.05), supervised_fixed_Case('strong_e3_i10_l2_v20_a010_g020', 3, 10, 2, 20, 0.1, 0.2), supervised_fixed_Case('longer_e5_i15_l3_v25_a005_g010', 5, 15, 3, 25, 0.05, 0.1)]

def supervised_fixed_main() -> None:
    out_dir = ROOT / 'runs' / 'rtl_supervised_fixed_sweep'
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = ROOT / 'runs' / 'rtl_supervised_fixed_sweep_summary.csv'
    rows = []
    for case in supervised_fixed_CASES:
        csv_path = out_dir / f'{case.name}.csv'
        run_cmd(['./02_scripts/run_test.sh', '03_rtl/tb/neuralcomputer/tb_supervised_fixed_trace.sv', 'tb_supervised_fixed_trace', '--', f'+CSV={csv_path}', f'+EPOCHS={case.epochs}', f'+INFER_TICKS={case.infer_ticks}', f'+LEARN_TICKS={case.learn_ticks}', f'+EVAL_TICKS={case.eval_ticks}', f'+ALPHA={case.alpha}', f'+GAMMA={case.gamma}'])
        max_abs = parse_max_abs(run_cmd([PY, '02_scripts/legacy/check_rtl_trace_legacy.py', '--kind', 'supervised-fixed', '--csv', str(csv_path), '--tol', str(case.tol), '--epochs', str(case.epochs), '--infer-ticks', str(case.infer_ticks), '--learn-ticks', str(case.learn_ticks), '--eval-ticks', str(case.eval_ticks), '--alpha', str(case.alpha), '--gamma', str(case.gamma)]).stdout)
        mse = final_mse(csv_path)
        rows.append({'case': case.name, 'epochs': case.epochs, 'infer_ticks': case.infer_ticks, 'learn_ticks': case.learn_ticks, 'eval_ticks': case.eval_ticks, 'alpha': case.alpha, 'gamma': case.gamma, 'max_abs_error': max_abs, 'final_mse': mse, 'status': 'pass', 'csv': rel(csv_path)})
        print(f'PASS {case.name} max_abs_error={max_abs} final_mse={mse}')
    write_summary(summary_path, rows)

# Supervised Grid
# Source: 02_scripts/exp_rtl_supervised_grid_sweep.py
# Sweep larger fixed-dataset supervised RTL learning curves.
@dataclass(frozen=True)
class supervised_grid_Case:
    name: str
    k0: int
    k1: int
    k2: int
    samples: int
    epochs: int
    infer_ticks: int
    learn_ticks: int
    eval_ticks: int
    alpha: float
    gamma: float
    tol: float = 5e-05
supervised_grid_CASES = [supervised_grid_Case('grid_3_4_2_s8_e2_i8_l2_v12_a005_g010', 3, 4, 2, 8, 2, 8, 2, 12, 0.05, 0.1), supervised_grid_Case('grid_4_8_4_s12_e2_i8_l2_v12_a004_g008', 4, 8, 4, 12, 2, 8, 2, 12, 0.04, 0.08), supervised_grid_Case('grid_6_12_6_s16_e2_i10_l2_v16_a003_g006', 6, 12, 6, 16, 2, 10, 2, 16, 0.03, 0.06), supervised_grid_Case('grid_8_16_8_s16_e1_i10_l2_v16_a002_g005', 8, 16, 8, 16, 1, 10, 2, 16, 0.02, 0.05)]

def supervised_grid_main() -> None:
    out_dir = ROOT / 'runs' / 'rtl_supervised_grid_sweep'
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [run_supervised_grid_trace(case, out_dir) for case in supervised_grid_CASES]
    write_summary(ROOT / 'runs' / 'rtl_supervised_grid_sweep_summary.csv', rows)

# Task Shape
# Source: 02_scripts/exp_rtl_task_shape_trace_sweep.py
# Run CartPole-shaped RTL supervised traces against PCNetNLayer.
@dataclass(frozen=True)
class task_shape_Case:
    name: str
    k0: int
    k1: int
    k2: int
    samples: int
    epochs: int
    infer_ticks: int
    learn_ticks: int
    eval_ticks: int
    alpha: float
    gamma: float
    tol: float = 5e-05
task_shape_CASES = [task_shape_Case('cartpole_value_policy_4_16_2', 2, 16, 4, 16, 2, 10, 2, 16, 0.03, 0.06)]

def task_shape_main() -> None:
    out_dir = ROOT / 'runs' / 'rtl_task_shape_trace_sweep'
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [run_supervised_grid_trace(case, out_dir) for case in task_shape_CASES]
    write_summary(ROOT / 'runs' / 'rtl_task_shape_trace_sweep_summary.csv', rows)

# Deep Scheduler
# Source: 02_scripts/exp_rtl_deep_scheduler_sweep.py
# Run narrow/deep pc_network_nlayer scheduler contract traces.
def deep_scheduler_run_h(h: int, out_dir: Path, tol: float, reuse_existing: bool) -> dict[str, object]:
    csv_path = out_dir / f'deep_scheduler_h{h}.csv'
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    env = cached_verilator_env(f'deep_scheduler_h{h}')
    if not (reuse_existing and csv_path.exists()):
        run_cmd(['./02_scripts/run_test.sh', '03_rtl/tb/neuralcomputer/tb_deep_scheduler_trace.sv', 'tb_deep_scheduler_trace', f'-GH={h}', '--', f'+CSV={csv_path}'], env=env)
    max_abs = parse_max_abs(run_cmd([PY, '02_scripts/legacy/check_rtl_trace_legacy.py', '--kind', 'deep-scheduler', '--csv', str(csv_path), '--h', str(h), '--tol', str(tol)]).stdout)
    print(f'PASS deep_scheduler_h{h} max_abs_error={max_abs}', flush=True)
    return {'case': f'deep_scheduler_h{h}', 'h': h, 'layers': 5, 'shape': f'1->{h}->{h}->{h}->23', 'max_abs_error': max_abs, 'tol': tol, 'csv': rel(csv_path), 'status': 'pass'}

def deep_scheduler_main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--hidden-widths', default='8,16')
    parser.add_argument('--tol', type=float, default=1e-05)
    parser.add_argument('--reuse-existing', action='store_true')
    args = parser.parse_args()
    widths = [int(v.strip()) for v in args.hidden_widths.split(',') if v.strip()]
    out_dir = ROOT / 'runs' / 'rtl_deep_scheduler_sweep'
    rows = [deep_scheduler_run_h(h, out_dir, args.tol, args.reuse_existing) for h in widths]
    write_summary(ROOT / 'runs' / 'rtl_deep_scheduler_sweep_summary.csv', rows)

# Frozen Env
# Source: 02_scripts/exp_rtl_frozen_env_trace.py
# Frozen CartPole environment-loop traces for RTL vs PCNetNLayer.
try:
    import gymnasium as gym
except ImportError:
    import gym

@dataclass(frozen=True)
class frozen_env_Case:
    name: str
    kind: str
    k0: int
    k1: int
    k2: int
    samples: int
    seed: int
    epochs: int
    infer_ticks: int
    learn_ticks: int
    eval_ticks: int
    alpha: float
    gamma: float
    tol: float = 5e-05
frozen_env_CASES = [frozen_env_Case('cartpole_value_frozen_seed42', 'cartpole_value', 2, 16, 4, 24, 42, 2, 10, 2, 16, 0.03, 0.06)]

def frozen_env_collect_cartpole_value(samples: int, seed: int) -> np.ndarray:
    env = gym.make('CartPole-v1')
    rng = np.random.default_rng(seed)
    obs = np.asarray(reset_env(env, seed), dtype=np.float64)
    rows = []
    while len(rows) < samples:
        action = int(rng.integers(0, 2))
        next_obs, reward, done, _ = step_env(env, action)
        target = np.zeros(2, dtype=np.float64)
        target[action] = float(reward)
        rows.append(np.concatenate([obs.astype(np.float64), target]))
        obs = np.asarray(reset_env(env, seed + len(rows)) if done else next_obs, dtype=np.float64)
    env.close()
    return np.asarray(rows, dtype=np.float64)

def frozen_env_write_datasets(out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    cartpole = frozen_env_collect_cartpole_value(samples=24, seed=42)
    datasets = {'cartpole_value_frozen_seed42': cartpole}
    for name, data in datasets.items():
        path = out_dir / f'{name}.dat'
        np.savetxt(path, data, fmt='%.9g')
        paths[name] = path
    return paths

def frozen_env_main() -> None:
    out_dir = ROOT / 'runs' / 'rtl_frozen_env_trace'
    data_dir = out_dir / 'data'
    data_paths = frozen_env_write_datasets(data_dir)
    rows = []
    for case in frozen_env_CASES:
        row = run_supervised_file_trace(case, data_paths[case.name], out_dir)
        row = {'case': row.pop('case'), 'kind': row.pop('kind'), 'k0': row.pop('k0'), 'k1': row.pop('k1'), 'k2': row.pop('k2'), 'samples': row.pop('samples'), 'seed': case.seed, **row}
        rows.append(row)
    write_summary(ROOT / 'runs' / 'rtl_frozen_env_trace_summary.csv', rows)

# Runner Batch
# Source: 02_scripts/exp_rtl_runner_batch_trace.py
# RTL traces from exact frozen update batches produced by the RL/AIF runners.
try:
    import gymnasium as gym
except ImportError:
    import gym

@dataclass(frozen=True)
class runner_batch_Case:
    name: str
    kind: str
    k0: int
    k1: int
    k2: int
    samples: int
    epochs: int = 2
    infer_ticks: int = 10
    learn_ticks: int = 2
    eval_ticks: int = 16
    alpha: float = 0.03
    gamma: float = 0.06
    tol: float = 5e-05
runner_batch_CASES = [runner_batch_Case('cartpole_value_td_batch_seed42', 'cartpole_value_td', 2, 16, 4, 24), runner_batch_Case('cartpole_policy_aif_batch_seed42', 'cartpole_policy_aif', 2, 16, 4, 24)]

def runner_batch_collect_cartpole(seed: int, samples: int) -> tuple[np.ndarray, np.ndarray]:
    discount = 0.99
    memory, history_states, value_model, policy_model = collect_cartpole_context(seed, max(80, samples))
    random.seed(seed + 10)
    minibatch = random.sample(memory, samples)
    states = np.stack([item[0] for item in minibatch]).astype(np.float32)
    next_states = np.stack([item[3] for item in minibatch]).astype(np.float32)
    actions = np.asarray([item[1] for item in minibatch], dtype=np.int64)
    rewards = np.asarray([item[2] for item in minibatch], dtype=np.float32)
    dones = np.asarray([item[4] for item in minibatch], dtype=np.bool_)
    next_policy = policy_model.probs_np(next_states)
    next_values = value_model.predict_np(next_states, target=True)
    targets = rewards + (~dones).astype(np.float32) * discount * np.sum(next_policy * next_values, axis=1)
    y = value_model.predict_np(states, target=False)
    y[np.arange(samples), actions] = targets
    value_rows = np.concatenate([states.astype(np.float64), y.astype(np.float64)], axis=1)
    policy_states = np.asarray(history_states[:samples], dtype=np.float32)
    values = value_model.predict_np(policy_states, target=False)
    logits = np.stack([cartpole_target_logits(row) for row in values], axis=0)
    policy_rows = np.concatenate([policy_states.astype(np.float64), logits], axis=1)
    return (value_rows, policy_rows)

def runner_batch_write_batches(out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cartpole_value, cartpole_policy = runner_batch_collect_cartpole(seed=42, samples=24)
    datasets = {'cartpole_value_td_batch_seed42': cartpole_value, 'cartpole_policy_aif_batch_seed42': cartpole_policy}
    paths = {}
    for name, data in datasets.items():
        path = out_dir / f'{name}.dat'
        np.savetxt(path, data, fmt='%.9g')
        paths[name] = path
    return paths

def runner_batch_main() -> None:
    out_dir = ROOT / 'runs' / 'rtl_runner_batch_trace'
    data_paths = runner_batch_write_batches(out_dir / 'data')
    rows = [run_supervised_file_trace(case, data_paths[case.name], out_dir) for case in runner_batch_CASES]
    write_summary(ROOT / 'runs' / 'rtl_runner_batch_trace_summary.csv', rows)

# Runner Update
# Source: 02_scripts/exp_rtl_runner_update_sequence.py
# Compare RTL/Python over a sequence of frozen runner-derived updates.
try:
    import gymnasium as gym
except ImportError:
    import gym

@dataclass(frozen=True)
class runner_update_Case:
    name: str
    k0: int
    k1: int
    k2: int
    samples_per_update: int
    updates: int
    infer_ticks: int = 10
    learn_ticks: int = 2
    eval_ticks: int = 16
    alpha: float = 0.03
    gamma: float = 0.06
    tol: float = 5e-05
runner_update_CASE = runner_update_Case('cartpole_value_td_sequence_seed42', 2, 16, 4, 12, 4)

def runner_update_write_sequence_data(case: runner_update_Case, out_dir: Path, seed: int=42) -> tuple[list[Path], Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    memory, _, value_model, policy_model = collect_cartpole_context(seed, n_transitions=96)
    rng = random.Random(seed + 100)
    paths = []
    manifest_path = out_dir / f'{case.name}_manifest.txt'
    with manifest_path.open('w') as manifest:
        for update_idx in range(case.updates):
            minibatch = rng.sample(memory, case.samples_per_update)
            states = np.stack([item[0] for item in minibatch]).astype(np.float32)
            next_states = np.stack([item[3] for item in minibatch]).astype(np.float32)
            actions = np.asarray([item[1] for item in minibatch], dtype=np.int64)
            rewards = np.asarray([item[2] for item in minibatch], dtype=np.float32)
            dones = np.asarray([item[4] for item in minibatch], dtype=np.bool_)
            next_policy = policy_model.probs_np(next_states)
            next_values = value_model.predict_np(next_states, target=True)
            targets = rewards + (~dones).astype(np.float32) * 0.99 * np.sum(next_policy * next_values, axis=1)
            y = value_model.predict_np(states, target=False)
            y[np.arange(case.samples_per_update), actions] = targets
            rows = np.concatenate([states.astype(np.float64), y.astype(np.float64)], axis=1)
            data_path = out_dir / f'{case.name}_update{update_idx}.dat'
            np.savetxt(data_path, rows, fmt='%.9g')
            manifest.write(f'{data_path}\n')
            paths.append(data_path)
    return (paths, manifest_path)

def runner_update_main() -> None:
    out_dir = ROOT / 'runs' / 'rtl_runner_update_sequence'
    data_paths, manifest_path = runner_update_write_sequence_data(runner_update_CASE, out_dir / 'data')
    summary_path = ROOT / 'runs' / 'rtl_runner_update_sequence_summary.csv'
    rows = []
    for update_idx, data_path in enumerate(data_paths):
        csv_path = out_dir / f'{runner_update_CASE.name}_update{update_idx}.csv'
        run_cmd(['./02_scripts/run_test.sh', '03_rtl/tb/neuralcomputer/tb_supervised_file_trace.sv', 'tb_supervised_file_trace', f'-GK0={runner_update_CASE.k0}', f'-GK1={runner_update_CASE.k1}', f'-GK2={runner_update_CASE.k2}', f'-GNUM_SAMPLES={runner_update_CASE.samples_per_update}', '--', f'+DATA={data_path}', f'+CSV={csv_path}', '+EPOCHS=1', f'+INFER_TICKS={runner_update_CASE.infer_ticks}', f'+LEARN_TICKS={runner_update_CASE.learn_ticks}', f'+EVAL_TICKS={runner_update_CASE.eval_ticks}', f'+ALPHA={runner_update_CASE.alpha}', f'+GAMMA={runner_update_CASE.gamma}'])
        max_abs = parse_max_abs(run_cmd([PY, '02_scripts/legacy/check_rtl_trace_legacy.py', '--kind', 'supervised-file', '--csv', str(csv_path), '--data', str(data_path), '--k0', str(runner_update_CASE.k0), '--k1', str(runner_update_CASE.k1), '--k2', str(runner_update_CASE.k2), '--samples', str(runner_update_CASE.samples_per_update), '--epochs', '1', '--infer-ticks', str(runner_update_CASE.infer_ticks), '--learn-ticks', str(runner_update_CASE.learn_ticks), '--eval-ticks', str(runner_update_CASE.eval_ticks), '--alpha', str(runner_update_CASE.alpha), '--gamma', str(runner_update_CASE.gamma), '--tol', str(runner_update_CASE.tol)]).stdout)
        mse = final_mse(csv_path)
        rows.append({'case': runner_update_CASE.name, 'update': update_idx, 'k0': runner_update_CASE.k0, 'k1': runner_update_CASE.k1, 'k2': runner_update_CASE.k2, 'samples': runner_update_CASE.samples_per_update, 'infer_ticks': runner_update_CASE.infer_ticks, 'learn_ticks': runner_update_CASE.learn_ticks, 'eval_ticks': runner_update_CASE.eval_ticks, 'alpha': runner_update_CASE.alpha, 'gamma': runner_update_CASE.gamma, 'max_abs_error': max_abs, 'final_mse': mse, 'status': 'pass', 'data': rel(data_path), 'csv': rel(csv_path), 'manifest': rel(manifest_path)})
        print(f'PASS update={update_idx} max_abs_error={max_abs} final_mse={mse}')
    write_summary(summary_path, rows)

# Runner Persistent
# Source: 02_scripts/exp_rtl_runner_persistent_sequence.py
# Persistent RTL/Python sequence checks for runner-derived update batches.
try:
    import gymnasium as gym
except ImportError:
    import gym

@dataclass(frozen=True)
class runner_persistent_Case:
    name: str
    kind: str
    k0: int
    k1: int
    k2: int
    samples_per_update: int
    updates: int
    infer_ticks: int = 10
    learn_ticks: int = 2
    eval_ticks: int = 16
    alpha: float = 0.03
    gamma: float = 0.06
    tol: float = 5e-05
runner_persistent_CASES = [runner_persistent_Case('cartpole_value_td_persistent_sequence_seed42', 'cartpole_value_td', 2, 16, 4, 12, 4), runner_persistent_Case('cartpole_policy_aif_persistent_sequence_seed42', 'cartpole_policy_aif', 2, 16, 4, 12, 4)]

def runner_persistent_cartpole_value_sequence(case: runner_persistent_Case, seed: int) -> np.ndarray:
    memory, _, value_model, policy_model = collect_cartpole_context(seed, n_transitions=128)
    rng = random.Random(seed + 100)
    updates = []
    for _ in range(case.updates):
        minibatch = rng.sample(memory, case.samples_per_update)
        states = np.stack([item[0] for item in minibatch]).astype(np.float32)
        next_states = np.stack([item[3] for item in minibatch]).astype(np.float32)
        actions = np.asarray([item[1] for item in minibatch], dtype=np.int64)
        rewards = np.asarray([item[2] for item in minibatch], dtype=np.float32)
        dones = np.asarray([item[4] for item in minibatch], dtype=np.bool_)
        next_policy = policy_model.probs_np(next_states)
        next_values = value_model.predict_np(next_states, target=True)
        targets = rewards + (~dones).astype(np.float32) * 0.99 * np.sum(next_policy * next_values, axis=1)
        y = value_model.predict_np(states, target=False)
        y[np.arange(case.samples_per_update), actions] = targets
        updates.append(np.concatenate([states.astype(np.float64), y.astype(np.float64)], axis=1))
    return np.vstack(updates)

def runner_persistent_cartpole_policy_sequence(case: runner_persistent_Case, seed: int) -> np.ndarray:
    _, history_states, value_model, _ = collect_cartpole_context(seed, n_transitions=128)
    updates = []
    cursor = 0
    for _ in range(case.updates):
        states = history_states[cursor:cursor + case.samples_per_update]
        cursor += case.samples_per_update
        values = value_model.predict_np(states, target=False)
        logits = np.stack([cartpole_target_logits(row) for row in values], axis=0)
        updates.append(np.concatenate([states.astype(np.float64), logits], axis=1))
    return np.vstack(updates)

def runner_persistent_build_flat_data(case: runner_persistent_Case, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    if case.kind == 'cartpole_value_td':
        data = runner_persistent_cartpole_value_sequence(case, seed=42)
    elif case.kind == 'cartpole_policy_aif':
        data = runner_persistent_cartpole_policy_sequence(case, seed=42)
    else:
        raise ValueError(f'unknown case kind {case.kind}')
    path = out_dir / f'{case.name}.dat'
    np.savetxt(path, data, fmt='%.9g')
    return path

def runner_persistent_run_case(case: runner_persistent_Case, out_dir: Path) -> dict[str, object]:
    data_path = runner_persistent_build_flat_data(case, out_dir / 'data')
    return run_supervised_file_trace(case, data_path, out_dir, sequence=True)

def runner_persistent_main() -> None:
    out_dir = ROOT / 'runs' / 'rtl_runner_persistent_sequence'
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [runner_persistent_run_case(case, out_dir) for case in runner_persistent_CASES]
    write_summary(ROOT / 'runs' / 'rtl_runner_persistent_sequence_summary.csv', rows)

# Four Layer
# Source: 02_scripts/exp_rtl_four_layer_sequence.py
# Four-layer persistent RTL/Python trace for HalfCheetah-sized input width.
four_layer_K0, four_layer_K3 = (1, 23)
four_layer_UPDATES = 2
four_layer_SAMPLES_PER_UPDATE = 6
four_layer_INFER_TICKS = 8
four_layer_LEARN_TICKS = 2
four_layer_EVAL_TICKS = 10
four_layer_ALPHA = 0.002
four_layer_GAMMA = 0.05
four_layer_TOL = 0.001

@dataclass(frozen=True)
class four_layer_Case:
    name: str
    kind: str
    data_kind: str
    k1: int
    k2: int
four_layer_DATA_KINDS = {'synthetic': 'synthetic'}

def four_layer_build_cases(widths: list[int], data_kinds: list[str]) -> list[four_layer_Case]:
    cases = []
    for width in widths:
        for data_kind in data_kinds:
            if data_kind != 'synthetic':
                raise ValueError(f'unknown data kind {data_kind}')
            name = f'four_layer_synthetic_1_{width}_{width}_23'
            kind = 'synthetic'
            cases.append(four_layer_Case(name, kind, data_kind, width, width))
    return cases

def four_layer_make_synthetic_data(path: Path) -> None:
    rng = np.random.default_rng(42)
    rows = []
    for update in range(four_layer_UPDATES):
        x = rng.normal(0.0, 0.35, size=(four_layer_SAMPLES_PER_UPDATE, four_layer_K3))
        base = x[:, update:update + 4].sum(axis=1, keepdims=True)
        y = 0.15 * np.tanh(base)
        rows.append(np.concatenate([x, y], axis=1))
    data = np.vstack(rows).astype(np.float64)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, data, fmt='%.9g')

def four_layer_make_data(case: four_layer_Case, data_path: Path) -> None:
    if case.data_kind == 'synthetic':
        four_layer_make_synthetic_data(data_path)
    else:
        raise ValueError(f'unknown data kind {case.data_kind}')

def four_layer_run_case(case: four_layer_Case, out_dir: Path, reuse_existing: bool=False, cache_binaries: bool=True) -> dict[str, object]:
    data_path = out_dir / f'{case.name}.dat'
    csv_path = out_dir / f'{case.name}.csv'
    four_layer_make_data(case, data_path)
    max_k = max(32, four_layer_K0, case.k1, case.k2, four_layer_K3)
    if not (reuse_existing and csv_path.exists()):
        env = os.environ.copy()
        if cache_binaries:
            env['VERILATOR_MDIR'] = f'obj_dir/trace4_k{four_layer_K0}_{case.k1}_{case.k2}_{four_layer_K3}_max{max_k}_u{four_layer_UPDATES}_s{four_layer_SAMPLES_PER_UPDATE}'
            env['VERILATOR_REUSE_BINARY'] = '1'
        run_cmd(['./02_scripts/run_test.sh', '03_rtl/tb/neuralcomputer/tb_supervised_sequence_file_trace4.sv', 'tb_supervised_sequence_file_trace4', f'-GK0={four_layer_K0}', f'-GK1={case.k1}', f'-GK2={case.k2}', f'-GK3={four_layer_K3}', f'-GMAX_K={max_k}', f'-GUPDATES={four_layer_UPDATES}', f'-GSAMPLES_PER_UPDATE={four_layer_SAMPLES_PER_UPDATE}', '--', f'+DATA={data_path}', f'+CSV={csv_path}', f'+INFER_TICKS={four_layer_INFER_TICKS}', f'+LEARN_TICKS={four_layer_LEARN_TICKS}', f'+EVAL_TICKS={four_layer_EVAL_TICKS}', f'+ALPHA={four_layer_ALPHA}', f'+GAMMA={four_layer_GAMMA}'], env=env)
    max_abs = parse_max_abs(run_cmd([PY, '02_scripts/legacy/check_rtl_trace_legacy.py', '--kind', 'supervised-sequence4', '--csv', str(csv_path), '--data', str(data_path), '--k0', str(four_layer_K0), '--k1', str(case.k1), '--k2', str(case.k2), '--k3', str(four_layer_K3), '--updates', str(four_layer_UPDATES), '--samples-per-update', str(four_layer_SAMPLES_PER_UPDATE), '--infer-ticks', str(four_layer_INFER_TICKS), '--learn-ticks', str(four_layer_LEARN_TICKS), '--eval-ticks', str(four_layer_EVAL_TICKS), '--alpha', str(four_layer_ALPHA), '--gamma', str(four_layer_GAMMA), '--tol', str(four_layer_TOL)]).stdout)
    with csv_path.open(newline='') as f:
        curve = list(csv.DictReader(f))
    row = {'case': case.name, 'kind': case.kind, 'k0': four_layer_K0, 'k1': case.k1, 'k2': case.k2, 'k3': four_layer_K3, 'updates': four_layer_UPDATES, 'samples_per_update': four_layer_SAMPLES_PER_UPDATE, 'max_abs_error': max_abs, 'tol': four_layer_TOL, 'final_mse': curve[-1]['mse'] if curve else '', 'status': 'pass', 'data': rel(data_path), 'csv': rel(csv_path)}
    print(f"PASS {row['case']} max_abs_error={max_abs} final_mse={row['final_mse']}", flush=True)
    return row

def four_layer_main() -> None:
    global four_layer_UPDATES, four_layer_SAMPLES_PER_UPDATE, four_layer_INFER_TICKS
    global four_layer_LEARN_TICKS, four_layer_EVAL_TICKS, four_layer_ALPHA
    global four_layer_GAMMA, four_layer_TOL
    parser = argparse.ArgumentParser()
    parser.add_argument('--hidden-widths', default='16,32,64', help='comma-separated hidden widths to test; use 64 or 256 as targeted longer runs')
    parser.add_argument('--data-kinds', default='synthetic', help=f"comma-separated data kinds from {','.join(four_layer_DATA_KINDS)}")
    parser.add_argument('--reuse-existing', action='store_true', help='reuse existing CSV traces and only rerun the Python checker/summary')
    parser.add_argument('--updates', type=int, default=four_layer_UPDATES)
    parser.add_argument('--samples-per-update', type=int, default=four_layer_SAMPLES_PER_UPDATE)
    parser.add_argument('--infer-ticks', type=int, default=four_layer_INFER_TICKS)
    parser.add_argument('--learn-ticks', type=int, default=four_layer_LEARN_TICKS)
    parser.add_argument('--eval-ticks', type=int, default=four_layer_EVAL_TICKS)
    parser.add_argument('--alpha', type=float, default=four_layer_ALPHA)
    parser.add_argument('--gamma', type=float, default=four_layer_GAMMA)
    parser.add_argument('--tol', type=float, default=four_layer_TOL)
    parser.add_argument('--no-cache-binaries', action='store_true', help='disable per-width Verilator binary cache')
    parser.add_argument('--verilator-build-jobs', type=int, default=None, help='set VERILATOR_BUILD_JOBS for parallel C++ build, e.g. 16 on this 32-core host')
    parser.add_argument('--verilator-verilate-jobs', type=int, default=None, help='set VERILATOR_VERILATE_JOBS for parallel Verilator front-end work')
    parser.add_argument('--verilator-output-split', type=int, default=None, help='set VERILATOR_OUTPUT_SPLIT for large generated models')
    parser.add_argument('--verilator-output-split-cfuncs', type=int, default=None, help='set VERILATOR_OUTPUT_SPLIT_CFUNCS for large generated functions')
    args = parser.parse_args()
    four_layer_UPDATES = args.updates
    four_layer_SAMPLES_PER_UPDATE = args.samples_per_update
    four_layer_INFER_TICKS = args.infer_ticks
    four_layer_LEARN_TICKS = args.learn_ticks
    four_layer_EVAL_TICKS = args.eval_ticks
    four_layer_ALPHA = args.alpha
    four_layer_GAMMA = args.gamma
    four_layer_TOL = args.tol
    if args.verilator_build_jobs is not None:
        os.environ['VERILATOR_BUILD_JOBS'] = str(args.verilator_build_jobs)
    if args.verilator_verilate_jobs is not None:
        os.environ['VERILATOR_VERILATE_JOBS'] = str(args.verilator_verilate_jobs)
    if args.verilator_output_split is not None:
        os.environ['VERILATOR_OUTPUT_SPLIT'] = str(args.verilator_output_split)
    if args.verilator_output_split_cfuncs is not None:
        os.environ['VERILATOR_OUTPUT_SPLIT_CFUNCS'] = str(args.verilator_output_split_cfuncs)
    widths = [int(v.strip()) for v in args.hidden_widths.split(',') if v.strip()]
    data_kinds = [v.strip() for v in args.data_kinds.split(',') if v.strip()]
    unknown = sorted(set(data_kinds) - set(four_layer_DATA_KINDS))
    if unknown:
        raise ValueError(f'unknown data kinds: {unknown}')
    cases = four_layer_build_cases(widths, data_kinds)
    out_dir = ROOT / 'runs' / 'rtl_four_layer_sequence'
    summary_path = ROOT / 'runs' / 'rtl_four_layer_sequence_summary.csv'
    rows = [four_layer_run_case(case, out_dir, reuse_existing=args.reuse_existing, cache_binaries=not args.no_cache_binaries) for case in cases]
    write_summary(summary_path, rows)

# Smoke 256
# Source: 02_scripts/exp_rtl_256_smoke.py
# Minimal hidden-256 RTL smoke runner.
def smoke_256_main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', default='runs/four_layer_256_smoke.csv')
    parser.add_argument('--mdir', default='obj_dir/four_layer_256_smoke')
    parser.add_argument('--tol', type=float, default=0.001)
    parser.add_argument('--reuse-existing', action='store_true')
    parser.add_argument('--verilator-build-jobs', type=int, default=1)
    parser.add_argument('--verilator-verilate-jobs', type=int, default=1)
    parser.add_argument('--verilator-output-split', type=int, default=50000)
    parser.add_argument('--verilator-output-split-cfuncs', type=int, default=50000)
    args = parser.parse_args()
    csv_path = ROOT / args.csv
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env['VERILATOR_MDIR'] = args.mdir
    env['VERILATOR_REUSE_BINARY'] = '1'
    env['VERILATOR_BUILD_JOBS'] = str(args.verilator_build_jobs)
    env['VERILATOR_VERILATE_JOBS'] = str(args.verilator_verilate_jobs)
    env['VERILATOR_OUTPUT_SPLIT'] = str(args.verilator_output_split)
    env['VERILATOR_OUTPUT_SPLIT_CFUNCS'] = str(args.verilator_output_split_cfuncs)
    (ROOT / args.mdir).mkdir(parents=True, exist_ok=True)
    if not args.reuse_existing:
        result = run_cmd(['./02_scripts/run_test.sh', '03_rtl/tb/neuralcomputer/tb_four_layer_256_smoke.sv', 'tb_four_layer_256_smoke', '--', f'+CSV={csv_path}'], env=env)
        if result.stdout:
            print(result.stdout, end='')
    result = run_cmd([PY, '02_scripts/legacy/check_rtl_trace_legacy.py', '--kind', 'four-layer', '--csv', str(csv_path), '--tol', str(args.tol)])
    print(result.stdout, end='')
    print(f'Saved smoke trace: {rel(csv_path)}')

# Kernel Bridge
# Export frozen runner PC kernels and compare active PCNetNLayer paths to the
# runner-owned PCNetNLayer views that can be driven by RTL-oriented traces.

def kernel_bridge_abs_stats(lhs: np.ndarray, rhs: np.ndarray) -> tuple[float, float]:
    delta = np.abs(np.asarray(lhs, dtype=np.float64) - np.asarray(rhs, dtype=np.float64))
    return (float(np.max(delta)), float(np.mean(delta)))

def kernel_bridge_f32_hex(value: float) -> str:
    bits = struct.unpack(">I", struct.pack(">f", np.float32(value)))[0]
    return f"32'h{bits:08X}"

def kernel_bridge_emit_theta_table(name: str, weights: np.ndarray) -> str:
    weights = np.asarray(weights, dtype=np.float32)
    rows = []
    for i, row in enumerate(weights):
        vals = ", ".join(kernel_bridge_f32_hex(v) for v in row)
        rows.append(f"    {i}: '{{ {vals} }}")
    body = ",\n".join(rows)
    return (
        f"  localparam logic [31:0] {name} [0:{weights.shape[0] - 1}][0:{weights.shape[1] - 1}] = '{{\n"
        f"{body}\n"
        f"  }};\n"
    )


def kernel_bridge_emit_theta_table_positional(name: str, weights: np.ndarray) -> str:
    weights = np.asarray(weights, dtype=np.float32)
    rows = []
    for row in weights:
        vals = ", ".join(kernel_bridge_f32_hex(v) for v in row)
        rows.append(f"    '{{ {vals} }}")
    body = ",\n".join(rows)
    return (
        f"  localparam logic [31:0] {name} [0:{weights.shape[0] - 1}][0:{weights.shape[1] - 1}] = '{{\n"
        f"{body}\n"
        f"  }};\n"
    )


def kernel_bridge_write_theta_pkg(weights: list[np.ndarray], case: str) -> None:
    k_lut = [int(weights[0].shape[0]), *[int(w.shape[1]) for w in weights]]
    out = [
        "// =====================================================================",
        "// theta_init_pkg.sv (auto-generated by rtl_sweep.py --suite kernel-bridge --rtl)",
        f"// case={case}",
        "// Contains frozen runner-kernel weights as IEEE-754 float32 bit patterns.",
        f"// K_LUT (bottom->top) = {k_lut}",
        "// =====================================================================\n",
        "package theta_init_pkg;\n",
    ]
    for idx, weight in enumerate(weights):
        out.append(kernel_bridge_emit_theta_table(f"THETA_L{idx}", weight))
        out.append("")
    # pc_network_nlayer contains a syntactic THETA_L2 reference in its
    # four-layer generate branch. Verilator resolves that name during
    # elaboration even for 3-layer instances, so 3-layer packages carry this
    # unused one-value table.
    for idx in range(len(weights), 3):
        out.append(kernel_bridge_emit_theta_table(f"THETA_L{idx}", np.zeros((1, 1), dtype=np.float32)))
        out.append("")
    out.append("endpackage : theta_init_pkg\n")
    (ROOT / "03_rtl" / "includes" / "theta_init_pkg.sv").write_text("\n".join(out), encoding="utf-8")

def kernel_bridge_artifact_spec(row: dict[str, object]) -> dict[str, object]:
    artifact = ROOT / str(row["artifact"])
    data = np.load(artifact)
    case = str(row["case"])
    if case == "cartpole_value_pc":
        weights = [data["layer0_W"], data["layer1_W"]]
        inputs = data["states"]
        num_layers = 3
        act_ids = [1, 0, 0]
    else:
        raise ValueError(f"unknown kernel bridge case: {case}")
    k_lut = [int(weights[0].shape[0]), *[int(w.shape[1]) for w in weights]]
    return {
        "artifact": artifact,
        "weights": [np.asarray(w, dtype=np.float32) for w in weights],
        "inputs": np.asarray(inputs, dtype=np.float32),
        "num_layers": num_layers,
        "act_ids": act_ids,
        "k_lut": k_lut,
        "samples": int(row["samples"]),
        "ticks": int(row["ticks"]),
        "gamma": float(row["gamma"]),
        "scale": float(row["scale"]),
    }

def kernel_bridge_run_rtl(rows: list[dict[str, object]], out_dir: Path) -> list[dict[str, object]]:
    theta_path = ROOT / "03_rtl" / "includes" / "theta_init_pkg.sv"
    original_theta = theta_path.read_text(encoding="utf-8")
    rtl_rows = []
    try:
        for row in rows:
            spec = kernel_bridge_artifact_spec(row)
            case = str(row["case"])
            data_path = out_dir / f"{case}_rtl_inputs.txt"
            csv_path = out_dir / f"{case}_rtl.csv"
            np.savetxt(data_path, spec["inputs"], fmt="%.9g")
            kernel_bridge_write_theta_pkg(spec["weights"], case)

            k_lut = spec["k_lut"]
            env = os.environ.copy()
            env["VERILATOR_MDIR"] = f"obj_dir/kernel_bridge_{case}"
            env["VERILATOR_BUILD_JOBS"] = env.get("VERILATOR_BUILD_JOBS", "1")
            env["VERILATOR_VERILATE_JOBS"] = env.get("VERILATOR_VERILATE_JOBS", "1")
            if spec["num_layers"] == 3:
                tb = "03_rtl/tb/neuralcomputer/tb_kernel_query_trace3.sv"
                top = "tb_kernel_query_trace3"
                generics = [
                    f"-GK0={k_lut[0]}",
                    f"-GK1={k_lut[1]}",
                    f"-GK2={k_lut[2]}",
                    "-GMAX_K=32",
                    f"-GACT0_ID={spec['act_ids'][0]}",
                    f"-GACT1_ID={spec['act_ids'][1]}",
                    f"-GACT2_ID={spec['act_ids'][2]}",
                ]
            else:
                tb = "03_rtl/tb/neuralcomputer/tb_kernel_query_trace4.sv"
                top = "tb_kernel_query_trace4"
                generics = [
                    f"-GK0={k_lut[0]}",
                    f"-GK1={k_lut[1]}",
                    f"-GK2={k_lut[2]}",
                    f"-GK3={k_lut[3]}",
                    "-GMAX_K=32",
                    f"-GACT0_ID={spec['act_ids'][0]}",
                    f"-GACT1_ID={spec['act_ids'][1]}",
                    f"-GACT2_ID={spec['act_ids'][2]}",
                    f"-GACT3_ID={spec['act_ids'][3]}",
                ]

            run_cmd(
                [
                    "./02_scripts/run_test.sh",
                    tb,
                    top,
                    *generics,
                    f"-GSAMPLES={spec['samples']}",
                    f"-GGTICKS={spec['ticks']}",
                    "--",
                    f"+DATA={data_path}",
                    f"+CSV={csv_path}",
                    f"+GAMMA={spec['gamma']}",
                ],
                env=env,
            )
            check = run_cmd(
                [
                    sys.executable,
                    "02_scripts/legacy/check_rtl_trace_legacy.py",
                    "--kind",
                    "kernel-query",
                    "--csv",
                    str(csv_path),
                    "--artifact",
                    str(spec["artifact"]),
                    "--k0",
                    str(k_lut[0]),
                    "--scale",
                    str(spec["scale"]),
                    "--tol",
                    "5e-4",
                ]
            )
            max_abs, mean_abs = parse_error_stats(check.stdout)
            print(f"{case}: rtl_max_abs={max_abs} rtl_mean_abs={mean_abs} csv={rel(csv_path)}")
            rtl_rows.append({
                "case": case,
                "rtl_csv": rel(csv_path),
                "rtl_inputs": rel(data_path),
                "rtl_max_abs_error": max_abs,
                "rtl_mean_abs_error": mean_abs,
                "artifact": row["artifact"],
            })
    finally:
        theta_path.write_text(original_theta, encoding="utf-8")
    return rtl_rows

def kernel_bridge_cartpole_value(out_dir: Path) -> dict[str, object]:
    seed = 42
    hidden = 16
    gamma_pc = 0.06
    query_ticks = 10
    value_scale = 100.0
    model = PCValueModel(
        hidden=hidden,
        lr=0.001,
        discount=0.99,
        seed=seed,
        gamma_pc=gamma_pc,
        n_infer=query_ticks,
        n_learn=2,
        n_query=query_ticks,
        adaptive_inference=False,
        settle_tol=1e-6,
        max_infer_ticks=query_ticks,
        max_query_ticks=query_ticks,
        value_scale=value_scale,
        init="from_bp",
        device=torch.device("cpu"),
        optimizer="adam",
        gradient_mode="pc",
    )
    rng = np.random.default_rng(seed)
    states = rng.normal(0.0, 0.5, size=(8, CARTPOLE_STATE_SIZE)).astype(np.float64)
    runner = model.predict_np(states, target=False)
    pcnet = model.pcnet_nlayer_query_np(states, target=False)
    artifact = out_dir / "cartpole_value_pc_kernel.npz"
    np.savez(
        artifact,
        states=states,
        active_outputs=runner,
        pcnet_outputs=pcnet,
        layer0_W=model.net.layer0.W,
        layer0_b=model.net.layer0.bias,
        layer1_W=model.net.layer1.W,
        layer1_b=model.net.layer1.bias,
    )
    return {
        "case": "cartpole_value_pc",
        "active_kernel": "PCValueModel.predict_np",
        "pcnet_oracle": "PCValueModel.pcnet_nlayer_query_np",
        "legacy_kernel": "",
        "shape": f"{CARTPOLE_ACTION_SIZE}->{hidden}->{CARTPOLE_STATE_SIZE}",
        "samples": len(states),
        "ticks": query_ticks,
        "gamma": gamma_pc,
        "scale": value_scale,
        "max_abs_active_vs_pcnet": kernel_bridge_abs_stats(runner, pcnet)[0],
        "mean_abs_active_vs_pcnet": kernel_bridge_abs_stats(runner, pcnet)[1],
        "max_abs_legacy_vs_pcnet": "",
        "mean_abs_legacy_vs_pcnet": "",
        "artifact": rel(artifact),
    }

def kernel_bridge_main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "pc_kernel_bridge")
    parser.add_argument("--rtl", action="store_true", help="run query-only RTL traces against the frozen kernel artifacts")
    args = parser.parse_args()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [kernel_bridge_cartpole_value(out_dir)]
    summary_path = out_dir / "summary.csv"
    with summary_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        legacy = ""
        if row["max_abs_legacy_vs_pcnet"] != "":
            legacy = (
                f" legacy_max_abs={row['max_abs_legacy_vs_pcnet']:.9g}"
                f" legacy_mean_abs={row['mean_abs_legacy_vs_pcnet']:.9g}"
            )
        print(
            f"{row['case']}: active_max_abs={row['max_abs_active_vs_pcnet']:.9g} "
            f"active_mean_abs={row['mean_abs_active_vs_pcnet']:.9g}{legacy} "
            f"artifact={row['artifact']}"
        )
    print(f"Saved kernel bridge summary: {rel(summary_path)}")
    if args.rtl:
        rtl_rows = kernel_bridge_run_rtl(rows, out_dir)
        rtl_summary_path = out_dir / "rtl_summary.csv"
        with rtl_summary_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rtl_rows[0].keys()))
            writer.writeheader()
            writer.writerows(rtl_rows)
        print(f"Saved kernel RTL summary: {rel(rtl_summary_path)}")


def cartpole_online_load_artifact(path: Path) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    data = np.load(path, allow_pickle=False)
    meta = json.loads(str(data["meta_json"]))
    arrays = {name: np.asarray(data[name], dtype=np.float32) for name in data.files if name != "meta_json"}
    return meta, arrays


def cartpole_online_full_aif_algorithm1_cmd(
    *,
    episodes: int,
    steps: int,
    seed: int,
    hidden: int,
    ambiguity_scale: float,
    out_dir: Path,
    artifact: Path,
) -> list[str]:
    return [
        "--episodes", str(episodes),
        "--seed", str(seed),
        "--hidden", str(hidden),
        "--device", "cpu",
        "--value-backend", "pc",
        "--policy-backend", "pc",
        "--transition-backend", "pc",
        "--observation-backend", "pc",
        "--pc-value-substrate", "online",
        "--pc-policy-substrate", "online",
        "--pc-transition-substrate", "online",
        "--pc-observation-substrate", "online",
        "--pc-optimizer", "online",
        "--pc-query", "2",
        "--pc-infer", "2",
        "--pc-learn", "1",
        "--no-adaptive-inference",
        "--continuous-pc-state",
        "--max-steps-per-episode", str(steps),
        "--infotime", "1",
        "--aif-target-mode", "algorithm1",
        "--aif-ambiguity-scale", str(ambiguity_scale),
        "--out-csv", str(out_dir / "full_aif_trace.csv"),
        "--export-op-artifact", str(artifact),
        "--export-op-csv", str(out_dir / "full_aif_ops.csv"),
    ]


def cartpole_online_kernel_shape(prefix: str, hidden: int) -> tuple[int, int, int, bool]:
    if prefix == "transition":
        return (CARTPOLE_STATE_SIZE, hidden, CARTPOLE_STATE_SIZE + CARTPOLE_ACTION_SIZE, True)
    if prefix in {"encoder", "decoder"}:
        return (CARTPOLE_STATE_SIZE, hidden, CARTPOLE_STATE_SIZE, True)
    if prefix in {"value", "policy"}:
        return (CARTPOLE_ACTION_SIZE, hidden, CARTPOLE_STATE_SIZE, False)
    raise ValueError(f"unknown kernel: {prefix}")


def cartpole_online_make_engine(meta: dict[str, object], arrays: dict[str, np.ndarray], prefix: str) -> OnlinePCEngine:
    k0, k1, k2, transition_acts = cartpole_online_kernel_shape(prefix, int(meta["hidden"]))
    act_lut = ["linear", "relu", "linear"] if transition_acts else ["relu", "linear", "linear"]
    engine = OnlinePCEngine(
        k_lut=[k0, k1, k2],
        act_lut=act_lut,
        alpha=0.0,
        gamma=0.1,
        seed=0,
        rtl_init=True,
        gen_k_lut=[8, 64, 64],
        top_rtl_width=True,
    )
    engine.net.layers[0].W = np.asarray(arrays[f"{prefix}_W0"], dtype=np.float64).copy()
    engine.net.layers[0].bias = np.asarray(arrays[f"{prefix}_b0"], dtype=np.float64).copy()
    engine.net.layers[1].W = np.asarray(arrays[f"{prefix}_W1"], dtype=np.float64).copy()
    engine.net.layers[1].bias = np.asarray(arrays[f"{prefix}_b1"], dtype=np.float64).copy()
    return engine


def cartpole_online_probe_name(op: dict[str, object]) -> str:
    return f"audit_probe_after__{op['name']}__{int(op['op_index'])}"


def cartpole_online_generate_learning_audit(
    meta: dict[str, object],
    arrays: dict[str, np.ndarray],
    ops_path: Path,
    expected_path: Path,
    audit_path: Path,
) -> int:
    kernels = ["encoder", "decoder", "value", "policy", "transition"]
    engines = {kernel: cartpole_online_make_engine(meta, arrays, kernel) for kernel in kernels}
    value_scale = float(meta.get("value_scale", 1.0))
    audit_rows: list[dict[str, object]] = []
    expected_rows: list[dict[str, object]] = []
    out_ops: list[dict[str, object]] = []
    last_query_before_learn: dict[str, np.ndarray] = {}
    audit_index = 100000

    for op in meta["ops"]:
        op_for_rtl = dict(op)
        op_for_rtl["op_index"] = len(out_ops)
        out_ops.append(op_for_rtl)

        kernel = str(op["kernel"])
        engine = engines[kernel]
        bottom = op["bottom"]
        engine.run_op(OnlinePCOp(
            name=str(op["name"]),
            ticks=int(op["ticks"]),
            alpha=float(op["alpha"]),
            gamma=float(op["gamma"]),
            top=np.asarray(op["top"], dtype=np.float64),
            bottom=None if bottom is None else np.asarray(bottom, dtype=np.float64),
            clamp_top=bool(op["clamp_top"]),
            clamp_bottom=bool(op["clamp_bottom"]),
            reset_state=bool(op["reset_state"]),
        ))
        got = np.asarray(engine.read_bottom(), dtype=np.float64)
        expected_rows.append({
            "op_index": op_for_rtl["op_index"],
            "source_op_index": int(op["op_index"]),
            "kernel": kernel,
            "name": str(op["name"]),
            "is_probe": 0,
            "out": got.copy(),
        })

        if float(op["alpha"]) == 0.0 and bool(op["clamp_top"]) and not bool(op["clamp_bottom"]):
            last_query_before_learn[kernel] = got.copy()

        if float(op["alpha"]) != 0.0 and bool(op["clamp_bottom"]):
            probe = {
                "op_index": len(out_ops),
                "kernel": kernel,
                "name": cartpole_online_probe_name(op),
                "ticks": int(op["ticks"]),
                "alpha": 0.0,
                "gamma": float(op["gamma"]) if float(op["gamma"]) != 0.0 else 0.1,
                "top": list(op["top"]),
                "bottom": None,
                "clamp_top": True,
                "clamp_bottom": False,
                "reset_state": True,
                "episode": int(op.get("episode", 0)),
                "step": int(op.get("step", 0)),
            }
            out_ops.append(probe)
            engine.run_op(OnlinePCOp(
                name=str(probe["name"]),
                ticks=int(probe["ticks"]),
                alpha=0.0,
                gamma=float(probe["gamma"]),
                top=np.asarray(probe["top"], dtype=np.float64),
                bottom=None,
                clamp_top=True,
                clamp_bottom=False,
                reset_state=True,
            ))
            probe_out = np.asarray(engine.read_bottom(), dtype=np.float64)
            before = last_query_before_learn.get(kernel)
            delta = float(np.max(np.abs(probe_out - before))) if before is not None else float("nan")
            expected_rows.append({
                "op_index": probe["op_index"],
                "source_op_index": int(op["op_index"]),
                "kernel": kernel,
                "name": str(probe["name"]),
                "is_probe": 1,
                "out": probe_out.copy(),
            })
            audit_rows.append({
                "audit_index": audit_index,
                "kernel": kernel,
                "learn_source_op_index": int(op["op_index"]),
                "learn_name": str(op["name"]),
                "probe_op_index": int(probe["op_index"]),
                "before_after_delta": delta,
                "probe_out": probe_out.copy(),
            })
            audit_index += 1
            last_query_before_learn[kernel] = probe_out.copy()

    ops_path.parent.mkdir(parents=True, exist_ok=True)
    with ops_path.open("w", encoding="utf-8") as f:
        for op in out_ops:
            kernel = str(op["kernel"])
            top = [float(v) for v in op["top"]]
            bottom_raw = op["bottom"]
            bottom = [] if bottom_raw is None else [float(v) for v in bottom_raw]
            if len(top) > 6:
                raise ValueError(f"audit op top vector too wide for {kernel}: {len(top)}")
            if len(bottom) > 4:
                raise ValueError(f"audit op bottom vector too wide for {kernel}: {len(bottom)}")
            values = [
                int(op["op_index"]),
                ONLINE_MIXED_KERNEL_IDS[kernel],
                int(op["ticks"]),
                float(op["alpha"]),
                float(op["gamma"]),
                int(bool(op["clamp_top"])),
                int(bool(op["clamp_bottom"])),
                int(bool(op["reset_state"])),
                *top,
                *([0.0] * (6 - len(top))),
                *bottom,
                *([0.0] * (4 - len(bottom))),
            ]
            f.write(" ".join(str(v) for v in values) + "\n")

    with expected_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["op_index", "source_op_index", "kernel", "name", "is_probe", "out_0", "out_1", "out_2", "out_3"])
        for row in expected_rows:
            out = np.asarray(row["out"], dtype=np.float64)
            padded = list(out) + [0.0] * (4 - len(out))
            writer.writerow([row["op_index"], row["source_op_index"], row["kernel"], row["name"], row["is_probe"], *padded[:4]])

    with audit_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "audit_index", "kernel", "learn_source_op_index", "learn_name",
            "probe_op_index", "before_after_delta", "probe_out_0", "probe_out_1", "probe_out_2", "probe_out_3",
        ])
        for row in audit_rows:
            out = np.asarray(row["probe_out"], dtype=np.float64)
            padded = list(out) + [0.0] * (4 - len(out))
            writer.writerow([
                row["audit_index"], row["kernel"], row["learn_source_op_index"], row["learn_name"],
                row["probe_op_index"], row["before_after_delta"], *padded[:4],
            ])
    return len(out_ops)


def cartpole_online_write_value_ops(meta: dict[str, object], path: Path) -> int:
    value_ops = [op for op in meta["ops"] if op["kernel"] == "value"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for op in value_ops:
            bottom = op["bottom"] if op["bottom"] is not None else [0.0, 0.0]
            values = [
                int(op["op_index"]),
                int(op["ticks"]),
                float(op["alpha"]),
                float(op["gamma"]),
                int(bool(op["clamp_bottom"])),
                *[float(v) for v in op["top"]],
                *[float(v) for v in bottom],
            ]
            f.write(" ".join(str(v) for v in values) + "\n")
    return len(value_ops)


def cartpole_online_write_value_theta(arrays: dict[str, np.ndarray]) -> None:
    weights = [arrays["value_W0"], arrays["value_W1"]]
    kernel_bridge_write_theta_pkg(weights, "cartpole_online_value")


def cartpole_online_write_kernel_ops(meta: dict[str, object], kernel: str, path: Path) -> int:
    ops = [op for op in meta["ops"] if op["kernel"] == kernel]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for op in ops:
            bottom = op["bottom"] if op["bottom"] is not None else [0.0] * len(op["output"])
            values = [
                int(op["op_index"]),
                int(op["ticks"]),
                float(op["alpha"]),
                float(op["gamma"]),
                int(bool(op["clamp_top"])),
                int(bool(op["clamp_bottom"])),
                int(bool(op["reset_state"])),
                *[float(v) for v in op["top"]],
                *[float(v) for v in bottom],
            ]
            f.write(" ".join(str(v) for v in values) + "\n")
    return len(ops)


def cartpole_online_write_kernel_theta(arrays: dict[str, np.ndarray], kernel: str) -> None:
    weights = [arrays[f"{kernel}_W0"], arrays[f"{kernel}_W1"]]
    kernel_bridge_write_theta_pkg(weights, f"cartpole_online_{kernel}")


ONLINE_MIXED_KERNEL_IDS = {
    "encoder": 0,
    "decoder": 1,
    "value": 2,
    "policy": 3,
    "transition": 4,
}


def cartpole_online_softmax(values: list[float] | np.ndarray) -> np.ndarray:
    z = np.asarray(values, dtype=np.float64)
    z = z - np.max(z)
    e = np.exp(z)
    return e / np.sum(e)


def cartpole_online_write_mixed_ops(meta: dict[str, object], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for op in meta["ops"]:
            kernel = str(op["kernel"])
            top = [float(v) for v in op["top"]]
            bottom_raw = op["bottom"]
            bottom = [] if bottom_raw is None else [float(v) for v in bottom_raw]
            if len(top) > 6:
                raise ValueError(f"mixed op top vector too wide for {kernel}: {len(top)}")
            if len(bottom) > 4:
                raise ValueError(f"mixed op bottom vector too wide for {kernel}: {len(bottom)}")
            values = [
                int(op["op_index"]),
                ONLINE_MIXED_KERNEL_IDS[kernel],
                int(op["ticks"]),
                float(op["alpha"]),
                float(op["gamma"]),
                int(bool(op["clamp_top"])),
                int(bool(op["clamp_bottom"])),
                int(bool(op["reset_state"])),
                *top,
                *([0.0] * (6 - len(top))),
                *bottom,
                *([0.0] * (4 - len(bottom))),
            ]
            f.write(" ".join(str(v) for v in values) + "\n")
    return len(meta["ops"])


def cartpole_online_write_aif_engine_scalar_ops(meta: dict[str, object], path: Path) -> int:
    terms_by_step = {
        (int(term["episode"]), int(term["step"])): term
        for term in meta.get("aif_terms", [])
    }
    ops_by_key = {
        (int(op["episode"]), int(op["step"]), str(op["name"])): op
        for op in meta["ops"]
    }
    discount = float(meta.get("discount", 0.99))
    epistemic_scale = float(meta.get("aif_epistemic_scale", 0.01))
    ambiguity_scale = float(meta.get("aif_ambiguity_scale", 0.0))
    capture_ids = {
        "cartpole_transition_query": 1,
        "cartpole_encoder_query_next": 2,
        "cartpole_decoder_query_next": 3,
        "cartpole_value_query_next": 4,
    }
    scalar_target_names = {
        "cartpole_value_infer",
        "cartpole_value_learn",
    }

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for op in meta["ops"]:
            kernel = str(op["kernel"])
            name = str(op["name"])
            episode = int(op["episode"])
            step = int(op["step"])
            top = [float(v) for v in op["top"]]
            bottom_raw = op["bottom"]
            bottom = [] if bottom_raw is None else [float(v) for v in bottom_raw]
            if len(top) > 6:
                raise ValueError(f"mixed op top vector too wide for {kernel}: {len(top)}")
            if len(bottom) > 4:
                raise ValueError(f"mixed op bottom vector too wide for {kernel}: {len(bottom)}")

            term = terms_by_step.get((episode, step), {})
            encoder_next = ops_by_key.get((episode, step, "cartpole_encoder_query_next"))
            policy_next = ops_by_key.get((episode, step, "cartpole_policy_query_next"))
            if encoder_next is None or policy_next is None:
                raise ValueError(f"missing Algorithm-1 scalar source ops for episode={episode} step={step}")
            obs_next = [float(v) for v in encoder_next["top"]]
            next_probs = [float(v) for v in cartpole_online_softmax(policy_next["output"])]

            values = [
                int(op["op_index"]),
                ONLINE_MIXED_KERNEL_IDS[kernel],
                int(op["ticks"]),
                float(op["alpha"]),
                float(op["gamma"]),
                int(bool(op["clamp_top"])),
                int(bool(op["clamp_bottom"])),
                int(bool(op["reset_state"])),
                capture_ids.get(name, 0),
                int(name in scalar_target_names),
                float(term.get("reward_term", 0.0)),
                discount,
                epistemic_scale,
                ambiguity_scale,
                *top,
                *([0.0] * (6 - len(top))),
                *bottom,
                *([0.0] * (4 - len(bottom))),
                *obs_next,
                *next_probs,
            ]
            f.write(" ".join(str(v) for v in values) + "\n")
    return len(meta["ops"])


def cartpole_online_write_aif_algorithm1_steps(meta: dict[str, object], path: Path) -> int:
    terms = list(meta.get("aif_terms", []))
    ops_by_key = {
        (int(op["episode"]), int(op["step"]), str(op["name"])): op
        for op in meta["ops"]
    }
    discount = float(meta.get("discount", 0.99))
    epistemic_scale = float(meta.get("aif_epistemic_scale", 0.01))
    ambiguity_scale = float(meta.get("aif_ambiguity_scale", 0.0))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for idx, term in enumerate(terms):
            episode = int(term["episode"])
            step = int(term["step"])
            encoder_current = ops_by_key[(episode, step, "cartpole_encoder_query_current")]
            encoder_next = ops_by_key[(episode, step, "cartpole_encoder_query_next")]
            transition_query = ops_by_key[(episode, step, "cartpole_transition_query")]
            policy_next = ops_by_key[(episode, step, "cartpole_policy_query_next")]
            policy_infer = ops_by_key[(episode, step, "cartpole_policy_infer")]
            learn_op = ops_by_key[(episode, step, "cartpole_encoder_learn")]
            query_ticks = int(encoder_current["ticks"])
            infer_ticks = int(ops_by_key[(episode, step, "cartpole_encoder_infer")]["ticks"])
            learn_ticks = int(learn_op["ticks"])
            alpha_learn = float(learn_op["alpha"])
            gamma_infer = float(encoder_current["gamma"])
            obs_current = [float(v) for v in encoder_current["top"]]
            obs_next = [float(v) for v in encoder_next["top"]]
            action_onehot = [float(v) for v in transition_query["top"][4:6]]
            policy_target = [float(v) for v in policy_infer["bottom"]]
            next_policy_probs = [float(v) for v in cartpole_online_softmax(policy_next["output"])]
            values = [
                idx,
                int(encoder_current["op_index"]),
                query_ticks,
                infer_ticks,
                learn_ticks,
                alpha_learn,
                gamma_infer,
                float(term["reward_term"]),
                discount,
                epistemic_scale,
                ambiguity_scale,
                *obs_current,
                *obs_next,
                *action_onehot,
                *policy_target,
                *next_policy_probs,
            ]
            f.write(" ".join(str(v) for v in values) + "\n")
    return len(terms)


def cartpole_online_write_aif_environment_steps(meta: dict[str, object], path: Path) -> int:
    terms = list(meta.get("aif_terms", []))
    ops_by_key = {
        (int(op["episode"]), int(op["step"]), str(op["name"])): op
        for op in meta["ops"]
    }
    discount = float(meta.get("discount", 0.99))
    epistemic_scale = float(meta.get("aif_epistemic_scale", 0.01))
    ambiguity_scale = float(meta.get("aif_ambiguity_scale", 0.0))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for idx, term in enumerate(terms):
            episode = int(term["episode"])
            step = int(term["step"])
            encoder_current = ops_by_key[(episode, step, "cartpole_encoder_query_current")]
            encoder_next = ops_by_key[(episode, step, "cartpole_encoder_query_next")]
            policy_infer = ops_by_key[(episode, step, "cartpole_policy_infer")]
            learn_op = ops_by_key[(episode, step, "cartpole_encoder_learn")]
            query_ticks = int(encoder_current["ticks"])
            infer_ticks = int(ops_by_key[(episode, step, "cartpole_encoder_infer")]["ticks"])
            learn_ticks = int(learn_op["ticks"])
            alpha_learn = float(learn_op["alpha"])
            gamma_infer = float(encoder_current["gamma"])
            obs_current = [float(v) for v in encoder_current["top"]]
            obs_next = [float(v) for v in encoder_next["top"]]
            policy_target = [float(v) for v in policy_infer["bottom"]]
            done = int(bool(term.get("done", False)))
            action = int(term["action"])
            values = [
                idx,
                int(encoder_current["op_index"]),
                query_ticks,
                infer_ticks,
                learn_ticks,
                alpha_learn,
                gamma_infer,
                float(term["reward_term"]),
                discount,
                epistemic_scale,
                ambiguity_scale,
                done,
                action,
                *obs_current,
                *obs_next,
                *policy_target,
            ]
            f.write(" ".join(str(v) for v in values) + "\n")
    return len(terms)


def cartpole_online_write_aif_scalar_terms(meta: dict[str, object], path: Path) -> int:
    terms = list(meta.get("aif_terms", []))
    ops_by_key = {
        (int(op["episode"]), int(op["step"]), str(op["name"])): op
        for op in meta["ops"]
    }
    discount = float(meta.get("discount", 0.99))
    epistemic_scale = float(meta.get("aif_epistemic_scale", 0.01))
    ambiguity_scale = float(meta.get("aif_ambiguity_scale", 0.0))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for idx, term in enumerate(terms):
            episode = int(term["episode"])
            step = int(term["step"])
            transition_query = ops_by_key[(episode, step, "cartpole_transition_query")]
            encoder_next = ops_by_key[(episode, step, "cartpole_encoder_query_next")]
            decoder_next = ops_by_key[(episode, step, "cartpole_decoder_query_next")]
            value_next = ops_by_key[(episode, step, "cartpole_value_query_next")]
            policy_next = ops_by_key[(episode, step, "cartpole_policy_query_next")]
            pred_next = [float(v) for v in transition_query["output"]]
            s_hat_next = [float(v) for v in encoder_next["output"]]
            decoded_obs = [float(v) for v in decoder_next["output"]]
            obs_next = [float(v) for v in encoder_next["top"]]
            next_probs = [float(v) for v in cartpole_online_softmax(policy_next["output"])]
            next_g = [float(v) for v in value_next["output"]]
            if abs(float(term.get("bootstrapped_efe", 0.0))) <= 1e-12:
                next_g = [0.0 for _ in next_g]
            values = [
                idx,
                float(term["reward_term"]),
                discount,
                epistemic_scale,
                ambiguity_scale,
                *pred_next,
                *s_hat_next,
                *decoded_obs,
                *obs_next,
                *next_probs,
                *next_g,
            ]
            f.write(" ".join(str(v) for v in values) + "\n")
    return len(terms)


def cartpole_online_write_mixed_theta(arrays: dict[str, np.ndarray]) -> None:
    def pad_weight(weight: np.ndarray) -> np.ndarray:
        weight = np.asarray(weight, dtype=np.float32)
        if weight.shape[0] > 256 or weight.shape[1] > 256:
            raise ValueError(f"weight shape {weight.shape} does not fit 256x256 mixed theta table")
        padded = np.zeros((256, 256), dtype=np.float32)
        padded[: weight.shape[0], : weight.shape[1]] = weight
        return padded

    kernels = ["encoder", "decoder", "value", "policy", "transition"]
    out = [
        "// =====================================================================",
        "// theta_init_pkg.sv (auto-generated by rtl_sweep.py --suite online-engine-top-mixed)",
        "// Contains five local Algorithm-1 PC kernel weight tables.",
        "// =====================================================================\n",
        "package theta_init_pkg;\n",
    ]
    out.append(kernel_bridge_emit_theta_table("THETA_L0", np.zeros((8, 256), dtype=np.float32)))
    out.append("")
    out.append(kernel_bridge_emit_theta_table("THETA_L1", np.zeros((256, 256), dtype=np.float32)))
    out.append("")
    out.append(kernel_bridge_emit_theta_table("THETA_L2", np.zeros((256, 32), dtype=np.float32)))
    out.append("")
    for kernel in kernels:
        prefix = kernel.upper()
        out.append(kernel_bridge_emit_theta_table_positional(f"{prefix}_THETA_L0", pad_weight(arrays[f"{kernel}_W0"])))
        out.append("")
        out.append(kernel_bridge_emit_theta_table_positional(f"{prefix}_THETA_L1", pad_weight(arrays[f"{kernel}_W1"])))
        out.append("")
    out.append("endpackage : theta_init_pkg\n")
    (ROOT / "03_rtl" / "includes" / "theta_init_pkg.sv").write_text("\n".join(out), encoding="utf-8")


def cartpole_online_mixed_top_rtl_main() -> None:
    parser = argparse.ArgumentParser(description="Replay full-AIF ops through one mixed five-engine RTL harness.")
    parser.add_argument("--artifact", type=Path, default=ROOT / "runs" / "full_aif_mixed_ops" / "full_aif_ops.npz")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "full_aif_mixed_ops")
    parser.add_argument("--tol", type=float, default=2e-03)
    parser.add_argument("--generate", action="store_true", help="generate a compact five-kernel full-AIF artifact before RTL replay")
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--hidden", type=int, default=4)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.generate:
        cmd = [
            "--episodes",
            "1",
            "--hidden",
            str(args.hidden),
            "--device",
            "cpu",
            "--value-backend",
            "pc",
            "--policy-backend",
            "pc",
            "--transition-backend",
            "pc",
            "--observation-backend",
            "pc",
            "--pc-value-substrate",
            "online",
            "--pc-policy-substrate",
            "online",
            "--pc-transition-substrate",
            "online",
            "--pc-observation-substrate",
            "online",
            "--pc-optimizer",
            "online",
            "--pc-query",
            "2",
            "--pc-infer",
            "2",
            "--pc-learn",
            "1",
            "--no-adaptive-inference",
            "--continuous-pc-state",
            "--max-steps-per-episode",
            str(args.steps),
            "--infotime",
            "1",
            "--out-csv",
            str(args.out_dir / "full_aif_trace.csv"),
            "--export-op-artifact",
            str(args.artifact),
            "--export-op-csv",
            str(args.out_dir / "full_aif_ops.csv"),
        ]
        print("Generating compact five-kernel full-AIF op artifact...", flush=True)
        run_cartpole_command("full-aif", cmd)

    meta, arrays = cartpole_online_load_artifact(args.artifact)
    required = ["encoder", "decoder", "value", "policy", "transition"]
    missing = [kernel for kernel in required if f"{kernel}_W0" not in arrays or f"{kernel}_W1" not in arrays]
    if missing:
        raise SystemExit(f"artifact is missing mixed RTL kernels: {', '.join(missing)}")

    replay_check = run_cmd([
        PY,
        "02_scripts/legacy/check_rtl_trace_legacy.py",
        "--kind",
        "cartpole-online-ops",
        "--artifact",
        str(args.artifact),
        "--tol",
        "5e-09",
    ])
    print(replay_check.stdout, end="")

    ops_path = args.out_dir / "mixed_top_ops.dat"
    rtl_csv = args.out_dir / "mixed_top_ops_rtl.csv"
    op_count = cartpole_online_write_mixed_ops(meta, ops_path)
    hidden = int(meta["hidden"])

    theta_path = ROOT / "03_rtl" / "includes" / "theta_init_pkg.sv"
    original_theta = theta_path.read_text(encoding="utf-8")
    try:
        cartpole_online_write_mixed_theta(arrays)
        env = os.environ.copy()
        env["VERILATOR_MDIR"] = "obj_dir/online_engine_top_mixed_ops"
        env["VERILATOR_BUILD_JOBS"] = env.get("VERILATOR_BUILD_JOBS", "1")
        env["VERILATOR_VERILATE_JOBS"] = env.get("VERILATOR_VERILATE_JOBS", "1")
        run_cmd([
            "./02_scripts/run_test.sh",
            "03_rtl/tb/online/tb_online_engine_top_mixed_ops.sv",
            "tb_online_engine_top_mixed_ops",
            f"-GHIDDEN={hidden}",
            "-GMAX_K=8",
            f"-GOPS={op_count}",
            "--",
            f"+DATA={ops_path}",
            f"+CSV={rtl_csv}",
        ], env=env)
        check = run_cmd([
            PY,
            "02_scripts/legacy/check_rtl_trace_legacy.py",
            "--kind",
            "cartpole-online-mixed-top-rtl",
            "--artifact",
            str(args.artifact),
            "--csv",
            str(rtl_csv),
            "--tol",
            str(args.tol),
        ])
        print(check.stdout, end="")
        print(f"Saved mixed online engine top RTL trace: {rel(rtl_csv)}")
    finally:
        theta_path.write_text(original_theta, encoding="utf-8")


def aif_engine_top_rtl_main() -> None:
    parser = argparse.ArgumentParser(description="Replay full-AIF ops through synthesizable aif_engine_top.")
    parser.add_argument("--artifact", type=Path, default=ROOT / "runs" / "full_aif_algorithm1_ops" / "full_aif_ops.npz")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "full_aif_algorithm1_ops")
    parser.add_argument("--tol", type=float, default=2e-03)
    parser.add_argument("--generate", action="store_true", help="generate a compact Algorithm-1-mode full-AIF artifact before RTL replay")
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--hidden", type=int, default=4)
    parser.add_argument("--aif-target-mode", choices=["legacy", "algorithm1"], default="algorithm1")
    parser.add_argument("--aif-ambiguity-scale", type=float, default=0.01)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.generate:
        cmd = [
            "--episodes",
            "1",
            "--hidden",
            str(args.hidden),
            "--device",
            "cpu",
            "--value-backend",
            "pc",
            "--policy-backend",
            "pc",
            "--transition-backend",
            "pc",
            "--observation-backend",
            "pc",
            "--pc-value-substrate",
            "online",
            "--pc-policy-substrate",
            "online",
            "--pc-transition-substrate",
            "online",
            "--pc-observation-substrate",
            "online",
            "--pc-optimizer",
            "online",
            "--pc-query",
            "2",
            "--pc-infer",
            "2",
            "--pc-learn",
            "1",
            "--no-adaptive-inference",
            "--continuous-pc-state",
            "--max-steps-per-episode",
            str(args.steps),
            "--infotime",
            "1",
            "--aif-target-mode",
            args.aif_target_mode,
            "--aif-ambiguity-scale",
            str(args.aif_ambiguity_scale),
            "--out-csv",
            str(args.out_dir / "full_aif_trace.csv"),
            "--export-op-artifact",
            str(args.artifact),
            "--export-op-csv",
            str(args.out_dir / "full_aif_ops.csv"),
        ]
        print("Generating compact Algorithm-1-mode full-AIF op artifact...", flush=True)
        run_cartpole_command("full-aif", cmd)

    meta, arrays = cartpole_online_load_artifact(args.artifact)
    required = ["encoder", "decoder", "value", "policy", "transition"]
    missing = [kernel for kernel in required if f"{kernel}_W0" not in arrays or f"{kernel}_W1" not in arrays]
    if missing:
        raise SystemExit(f"artifact is missing aif_engine_top kernels: {', '.join(missing)}")

    replay_check = run_cmd([
        PY,
        "02_scripts/legacy/check_rtl_trace_legacy.py",
        "--kind",
        "cartpole-online-ops",
        "--artifact",
        str(args.artifact),
        "--tol",
        "5e-09",
    ])
    print(replay_check.stdout, end="")
    if meta.get("aif_terms"):
        term_check = run_cmd([
            PY,
            "02_scripts/legacy/check_rtl_trace_legacy.py",
            "--kind",
            "cartpole-aif-terms",
            "--artifact",
            str(args.artifact),
            "--tol",
            "1e-09",
        ])
        print(term_check.stdout, end="")

    ops_path = args.out_dir / "aif_engine_ops.dat"
    rtl_csv = args.out_dir / "aif_engine_ops_rtl.csv"
    op_count = cartpole_online_write_mixed_ops(meta, ops_path)
    hidden = int(meta["hidden"])

    theta_path = ROOT / "03_rtl" / "includes" / "theta_init_pkg.sv"
    original_theta = theta_path.read_text(encoding="utf-8")
    try:
        cartpole_online_write_mixed_theta(arrays)
        env = os.environ.copy()
        env["VERILATOR_MDIR"] = "obj_dir/aif_engine_top_ops"
        env["VERILATOR_BUILD_JOBS"] = env.get("VERILATOR_BUILD_JOBS", "1")
        env["VERILATOR_VERILATE_JOBS"] = env.get("VERILATOR_VERILATE_JOBS", "1")
        run_cmd([
            "./02_scripts/run_test.sh",
            "03_rtl/tb/aif/tb_aif_engine_top_ops.sv",
            "tb_aif_engine_top_ops",
            f"-GHIDDEN={hidden}",
            "-GMAX_K=8",
            f"-GOPS={op_count}",
            "--",
            f"+DATA={ops_path}",
            f"+CSV={rtl_csv}",
        ], env=env)
        check = run_cmd([
            PY,
            "02_scripts/legacy/check_rtl_trace_legacy.py",
            "--kind",
            "cartpole-online-mixed-top-rtl",
            "--artifact",
            str(args.artifact),
            "--csv",
            str(rtl_csv),
            "--tol",
            str(args.tol),
        ])
        print(check.stdout, end="")
        print(f"Saved aif_engine_top RTL trace: {rel(rtl_csv)}")
    finally:
        theta_path.write_text(original_theta, encoding="utf-8")


def aif_engine_top_scalar_rtl_main() -> None:
    parser = argparse.ArgumentParser(description="Replay full-AIF ops through aif_engine_top with RTL scalar EFE targets.")
    parser.add_argument("--artifact", type=Path, default=ROOT / "runs" / "full_aif_algorithm1_ops" / "full_aif_ops.npz")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "full_aif_algorithm1_ops")
    parser.add_argument("--tol", type=float, default=2e-03)
    parser.add_argument("--generate", action="store_true", help="generate a compact Algorithm-1-mode full-AIF artifact before RTL replay")
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--hidden", type=int, default=4)
    parser.add_argument("--aif-ambiguity-scale", type=float, default=0.01)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.generate:
        cmd = [
            "--episodes",
            "1",
            "--hidden",
            str(args.hidden),
            "--device",
            "cpu",
            "--value-backend",
            "pc",
            "--policy-backend",
            "pc",
            "--transition-backend",
            "pc",
            "--observation-backend",
            "pc",
            "--pc-value-substrate",
            "online",
            "--pc-policy-substrate",
            "online",
            "--pc-transition-substrate",
            "online",
            "--pc-observation-substrate",
            "online",
            "--pc-optimizer",
            "online",
            "--pc-query",
            "2",
            "--pc-infer",
            "2",
            "--pc-learn",
            "1",
            "--no-adaptive-inference",
            "--continuous-pc-state",
            "--max-steps-per-episode",
            str(args.steps),
            "--infotime",
            "1",
            "--aif-target-mode",
            "algorithm1",
            "--aif-ambiguity-scale",
            str(args.aif_ambiguity_scale),
            "--out-csv",
            str(args.out_dir / "full_aif_trace.csv"),
            "--export-op-artifact",
            str(args.artifact),
            "--export-op-csv",
            str(args.out_dir / "full_aif_ops.csv"),
        ]
        print("Generating compact Algorithm-1-mode full-AIF op artifact...", flush=True)
        run_cartpole_command("full-aif", cmd)

    meta, arrays = cartpole_online_load_artifact(args.artifact)
    required = ["encoder", "decoder", "value", "policy", "transition"]
    missing = [kernel for kernel in required if f"{kernel}_W0" not in arrays or f"{kernel}_W1" not in arrays]
    if missing:
        raise SystemExit(f"artifact is missing aif_engine_top kernels: {', '.join(missing)}")
    if not meta.get("aif_terms"):
        raise SystemExit("artifact has no aif_terms; generate with --aif-target-mode algorithm1")

    replay_check = run_cmd([
        PY,
        "02_scripts/legacy/check_rtl_trace_legacy.py",
        "--kind",
        "cartpole-online-ops",
        "--artifact",
        str(args.artifact),
        "--tol",
        "5e-09",
    ])
    print(replay_check.stdout, end="")
    term_check = run_cmd([
        PY,
        "02_scripts/legacy/check_rtl_trace_legacy.py",
        "--kind",
        "cartpole-aif-terms",
        "--artifact",
        str(args.artifact),
        "--tol",
        "1e-09",
    ])
    print(term_check.stdout, end="")

    ops_path = args.out_dir / "aif_engine_scalar_ops.dat"
    rtl_csv = args.out_dir / "aif_engine_scalar_ops_rtl.csv"
    op_count = cartpole_online_write_aif_engine_scalar_ops(meta, ops_path)
    hidden = int(meta["hidden"])

    theta_path = ROOT / "03_rtl" / "includes" / "theta_init_pkg.sv"
    original_theta = theta_path.read_text(encoding="utf-8")
    try:
        cartpole_online_write_mixed_theta(arrays)
        env = os.environ.copy()
        env["VERILATOR_MDIR"] = "obj_dir/aif_engine_top_scalar_ops"
        env["VERILATOR_BUILD_JOBS"] = env.get("VERILATOR_BUILD_JOBS", "1")
        env["VERILATOR_VERILATE_JOBS"] = env.get("VERILATOR_VERILATE_JOBS", "1")
        run_cmd([
            "./02_scripts/run_test.sh",
            "03_rtl/tb/aif/tb_aif_engine_top_scalar_ops.sv",
            "tb_aif_engine_top_scalar_ops",
            f"-GHIDDEN={hidden}",
            "-GMAX_K=8",
            f"-GOPS={op_count}",
            "--",
            f"+DATA={ops_path}",
            f"+CSV={rtl_csv}",
        ], env=env)
        check = run_cmd([
            PY,
            "02_scripts/legacy/check_rtl_trace_legacy.py",
            "--kind",
            "cartpole-online-mixed-top-rtl",
            "--artifact",
            str(args.artifact),
            "--csv",
            str(rtl_csv),
            "--tol",
            str(args.tol),
        ])
        print(check.stdout, end="")
        print(f"Saved scalar-integrated aif_engine_top RTL trace: {rel(rtl_csv)}")
    finally:
        theta_path.write_text(original_theta, encoding="utf-8")


def aif_algorithm1_step_rtl_main() -> None:
    parser = argparse.ArgumentParser(description="Replay Algorithm-1 environment steps through an autonomous RTL step controller.")
    parser.add_argument("--artifact", type=Path, default=ROOT / "runs" / "full_aif_algorithm1_ops" / "full_aif_ops.npz")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "full_aif_algorithm1_ops")
    parser.add_argument("--tol", type=float, default=2e-03)
    parser.add_argument("--generate", action="store_true", help="generate a compact Algorithm-1-mode full-AIF artifact before RTL replay")
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--hidden", type=int, default=4)
    parser.add_argument("--aif-ambiguity-scale", type=float, default=0.01)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.generate:
        cmd = [
            "--episodes",
            "1",
            "--hidden",
            str(args.hidden),
            "--device",
            "cpu",
            "--value-backend",
            "pc",
            "--policy-backend",
            "pc",
            "--transition-backend",
            "pc",
            "--observation-backend",
            "pc",
            "--pc-value-substrate",
            "online",
            "--pc-policy-substrate",
            "online",
            "--pc-transition-substrate",
            "online",
            "--pc-observation-substrate",
            "online",
            "--pc-optimizer",
            "online",
            "--pc-query",
            "2",
            "--pc-infer",
            "2",
            "--pc-learn",
            "1",
            "--no-adaptive-inference",
            "--continuous-pc-state",
            "--max-steps-per-episode",
            str(args.steps),
            "--infotime",
            "1",
            "--aif-target-mode",
            "algorithm1",
            "--aif-ambiguity-scale",
            str(args.aif_ambiguity_scale),
            "--out-csv",
            str(args.out_dir / "full_aif_trace.csv"),
            "--export-op-artifact",
            str(args.artifact),
            "--export-op-csv",
            str(args.out_dir / "full_aif_ops.csv"),
        ]
        print("Generating compact Algorithm-1-mode full-AIF op artifact...", flush=True)
        run_cartpole_command("full-aif", cmd)

    meta, arrays = cartpole_online_load_artifact(args.artifact)
    required = ["encoder", "decoder", "value", "policy", "transition"]
    missing = [kernel for kernel in required if f"{kernel}_W0" not in arrays or f"{kernel}_W1" not in arrays]
    if missing:
        raise SystemExit(f"artifact is missing aif_algorithm1_step kernels: {', '.join(missing)}")
    if not meta.get("aif_terms"):
        raise SystemExit("artifact has no aif_terms; generate with --aif-target-mode algorithm1")

    replay_check = run_cmd([
        PY,
        "02_scripts/legacy/check_rtl_trace_legacy.py",
        "--kind",
        "cartpole-online-ops",
        "--artifact",
        str(args.artifact),
        "--tol",
        "5e-09",
    ])
    print(replay_check.stdout, end="")
    term_check = run_cmd([
        PY,
        "02_scripts/legacy/check_rtl_trace_legacy.py",
        "--kind",
        "cartpole-aif-terms",
        "--artifact",
        str(args.artifact),
        "--tol",
        "1e-09",
    ])
    print(term_check.stdout, end="")

    steps_path = args.out_dir / "aif_algorithm1_steps.dat"
    rtl_csv = args.out_dir / "aif_algorithm1_step_rtl.csv"
    step_count = cartpole_online_write_aif_algorithm1_steps(meta, steps_path)
    hidden = int(meta["hidden"])

    theta_path = ROOT / "03_rtl" / "includes" / "theta_init_pkg.sv"
    original_theta = theta_path.read_text(encoding="utf-8")
    try:
        cartpole_online_write_mixed_theta(arrays)
        env = os.environ.copy()
        env["VERILATOR_MDIR"] = "obj_dir/aif_algorithm1_step_ops"
        env["VERILATOR_BUILD_JOBS"] = env.get("VERILATOR_BUILD_JOBS", "1")
        env["VERILATOR_VERILATE_JOBS"] = env.get("VERILATOR_VERILATE_JOBS", "1")
        run_cmd([
            "./02_scripts/run_test.sh",
            "03_rtl/tb/aif/tb_aif_algorithm1_step_ops.sv",
            "tb_aif_algorithm1_step_ops",
            f"-GHIDDEN={hidden}",
            "-GMAX_K=8",
            f"-GSTEPS={step_count}",
            "--",
            f"+DATA={steps_path}",
            f"+CSV={rtl_csv}",
        ], env=env)
        check = run_cmd([
            PY,
            "02_scripts/legacy/check_rtl_trace_legacy.py",
            "--kind",
            "cartpole-online-mixed-top-rtl",
            "--artifact",
            str(args.artifact),
            "--csv",
            str(rtl_csv),
            "--tol",
            str(args.tol),
        ])
        print(check.stdout, end="")
        print(f"Saved Algorithm-1 step-controller RTL trace: {rel(rtl_csv)}")
    finally:
        theta_path.write_text(original_theta, encoding="utf-8")


def aif_environment_loop_rtl_main() -> None:
    parser = argparse.ArgumentParser(description="Replay Algorithm-1 through the environment valid/ready RTL boundary.")
    parser.add_argument("--artifact", type=Path, default=ROOT / "runs" / "full_aif_algorithm1_ops" / "full_aif_ops.npz")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "full_aif_algorithm1_ops")
    parser.add_argument("--tol", type=float, default=2e-03)
    parser.add_argument("--generate", action="store_true", help="generate a compact Algorithm-1-mode full-AIF artifact before RTL replay")
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--hidden", type=int, default=4)
    parser.add_argument("--aif-ambiguity-scale", type=float, default=0.01)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.generate:
        cmd = [
            "--episodes",
            "1",
            "--hidden",
            str(args.hidden),
            "--device",
            "cpu",
            "--value-backend",
            "pc",
            "--policy-backend",
            "pc",
            "--transition-backend",
            "pc",
            "--observation-backend",
            "pc",
            "--pc-value-substrate",
            "online",
            "--pc-policy-substrate",
            "online",
            "--pc-transition-substrate",
            "online",
            "--pc-observation-substrate",
            "online",
            "--pc-optimizer",
            "online",
            "--pc-query",
            "2",
            "--pc-infer",
            "2",
            "--pc-learn",
            "1",
            "--no-adaptive-inference",
            "--continuous-pc-state",
            "--max-steps-per-episode",
            str(args.steps),
            "--infotime",
            "1",
            "--aif-target-mode",
            "algorithm1",
            "--aif-ambiguity-scale",
            str(args.aif_ambiguity_scale),
            "--out-csv",
            str(args.out_dir / "full_aif_trace.csv"),
            "--export-op-artifact",
            str(args.artifact),
            "--export-op-csv",
            str(args.out_dir / "full_aif_ops.csv"),
        ]
        print("Generating compact Algorithm-1-mode full-AIF op artifact...", flush=True)
        run_cartpole_command("full-aif", cmd)

    meta, arrays = cartpole_online_load_artifact(args.artifact)
    required = ["encoder", "decoder", "value", "policy", "transition"]
    missing = [kernel for kernel in required if f"{kernel}_W0" not in arrays or f"{kernel}_W1" not in arrays]
    if missing:
        raise SystemExit(f"artifact is missing aif_environment_loop kernels: {', '.join(missing)}")
    if not meta.get("aif_terms"):
        raise SystemExit("artifact has no aif_terms; generate with --aif-target-mode algorithm1")

    replay_check = run_cmd([
        PY,
        "02_scripts/legacy/check_rtl_trace_legacy.py",
        "--kind",
        "cartpole-online-ops",
        "--artifact",
        str(args.artifact),
        "--tol",
        "5e-09",
    ])
    print(replay_check.stdout, end="")
    term_check = run_cmd([
        PY,
        "02_scripts/legacy/check_rtl_trace_legacy.py",
        "--kind",
        "cartpole-aif-terms",
        "--artifact",
        str(args.artifact),
        "--tol",
        "1e-09",
    ])
    print(term_check.stdout, end="")

    steps_path = args.out_dir / "aif_environment_steps.dat"
    rtl_csv = args.out_dir / "aif_environment_loop_rtl.csv"
    step_count = cartpole_online_write_aif_environment_steps(meta, steps_path)
    hidden = int(meta["hidden"])

    theta_path = ROOT / "03_rtl" / "includes" / "theta_init_pkg.sv"
    original_theta = theta_path.read_text(encoding="utf-8")
    try:
        cartpole_online_write_mixed_theta(arrays)
        env = os.environ.copy()
        env["VERILATOR_MDIR"] = "obj_dir/aif_environment_loop_ops"
        env["VERILATOR_BUILD_JOBS"] = env.get("VERILATOR_BUILD_JOBS", "1")
        env["VERILATOR_VERILATE_JOBS"] = env.get("VERILATOR_VERILATE_JOBS", "1")
        run_cmd([
            "./02_scripts/run_test.sh",
            "03_rtl/tb/aif/tb_aif_environment_loop_ops.sv",
            "tb_aif_environment_loop_ops",
            f"-GHIDDEN={hidden}",
            "-GMAX_K=8",
            f"-GSTEPS={step_count}",
            "--",
            f"+DATA={steps_path}",
            f"+CSV={rtl_csv}",
        ], env=env)
        check = run_cmd([
            PY,
            "02_scripts/legacy/check_rtl_trace_legacy.py",
            "--kind",
            "cartpole-online-env-loop-rtl",
            "--artifact",
            str(args.artifact),
            "--csv",
            str(rtl_csv),
            "--tol",
            str(args.tol),
        ])
        print(check.stdout, end="")
        print(f"Saved environment-loop RTL trace: {rel(rtl_csv)}")
    finally:
        theta_path.write_text(original_theta, encoding="utf-8")


def aif_learning_audit_rtl_main() -> None:
    parser = argparse.ArgumentParser(description="Audit RTL online learning for encoder/decoder/transition/policy/value PC kernels.")
    parser.add_argument("--artifact", type=Path, default=ROOT / "runs" / "full_aif_algorithm1_ops" / "full_aif_ops.npz")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "full_aif_algorithm1_ops")
    parser.add_argument("--tol", type=float, default=2e-03)
    parser.add_argument("--min-delta", type=float, default=1e-07)
    parser.add_argument("--generate", action="store_true", help="generate a compact Algorithm-1-mode full-AIF artifact before RTL replay")
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--hidden", type=int, default=4)
    parser.add_argument("--aif-ambiguity-scale", type=float, default=0.01)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.generate:
        cmd = [
            "--episodes", "1",
            "--hidden", str(args.hidden),
            "--device", "cpu",
            "--value-backend", "pc",
            "--policy-backend", "pc",
            "--transition-backend", "pc",
            "--observation-backend", "pc",
            "--pc-value-substrate", "online",
            "--pc-policy-substrate", "online",
            "--pc-transition-substrate", "online",
            "--pc-observation-substrate", "online",
            "--pc-optimizer", "online",
            "--pc-query", "2",
            "--pc-infer", "2",
            "--pc-learn", "1",
            "--no-adaptive-inference",
            "--continuous-pc-state",
            "--max-steps-per-episode", str(args.steps),
            "--infotime", "1",
            "--aif-target-mode", "algorithm1",
            "--aif-ambiguity-scale", str(args.aif_ambiguity_scale),
            "--out-csv", str(args.out_dir / "full_aif_trace.csv"),
            "--export-op-artifact", str(args.artifact),
            "--export-op-csv", str(args.out_dir / "full_aif_ops.csv"),
        ]
        print("Generating compact Algorithm-1-mode full-AIF op artifact...", flush=True)
        run_cartpole_command("full-aif", cmd)

    meta, arrays = cartpole_online_load_artifact(args.artifact)
    required = ["encoder", "decoder", "value", "policy", "transition"]
    missing = [kernel for kernel in required if f"{kernel}_W0" not in arrays or f"{kernel}_W1" not in arrays]
    if missing:
        raise SystemExit(f"artifact is missing learning-audit kernels: {', '.join(missing)}")

    ops_path = args.out_dir / "aif_learning_audit_ops.dat"
    expected_path = args.out_dir / "aif_learning_audit_expected.csv"
    audit_path = args.out_dir / "aif_learning_audit.csv"
    rtl_csv = args.out_dir / "aif_learning_audit_rtl.csv"
    op_count = cartpole_online_generate_learning_audit(meta, arrays, ops_path, expected_path, audit_path)
    hidden = int(meta["hidden"])

    theta_path = ROOT / "03_rtl" / "includes" / "theta_init_pkg.sv"
    original_theta = theta_path.read_text(encoding="utf-8")
    try:
        cartpole_online_write_mixed_theta(arrays)
        env = os.environ.copy()
        env["VERILATOR_MDIR"] = "obj_dir/aif_learning_audit_ops"
        env["VERILATOR_BUILD_JOBS"] = env.get("VERILATOR_BUILD_JOBS", "1")
        env["VERILATOR_VERILATE_JOBS"] = env.get("VERILATOR_VERILATE_JOBS", "1")
        run_cmd([
            "./02_scripts/run_test.sh",
            "03_rtl/tb/aif/tb_aif_engine_top_ops.sv",
            "tb_aif_engine_top_ops",
            f"-GHIDDEN={hidden}",
            "-GMAX_K=8",
            f"-GOPS={op_count}",
            "--",
            f"+DATA={ops_path}",
            f"+CSV={rtl_csv}",
        ], env=env)
        check = run_cmd([
            PY,
            "02_scripts/legacy/check_rtl_trace_legacy.py",
            "--kind",
            "cartpole-online-learning-audit-rtl",
            "--csv",
            str(rtl_csv),
            "--expected",
            str(expected_path),
            "--audit",
            str(audit_path),
            "--tol",
            str(args.tol),
            "--min-delta",
            str(args.min_delta),
        ])
        print(check.stdout, end="")
        print(f"Saved learning audit RTL trace: {rel(rtl_csv)}")
    finally:
        theta_path.write_text(original_theta, encoding="utf-8")


def aif_long_replay_rtl_main() -> None:
    parser = argparse.ArgumentParser(
        description="Run longer seeded Algorithm-1 replays through env-loop RTL and five-kernel learning audit."
    )
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "full_aif_long_replay")
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    parser.add_argument("--hidden", type=int, default=4)
    parser.add_argument("--tol", type=float, default=5e-03)
    parser.add_argument("--min-delta", type=float, default=1e-07)
    parser.add_argument("--aif-ambiguity-scale", type=float, default=0.01)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    theta_path = ROOT / "03_rtl" / "includes" / "theta_init_pkg.sv"
    original_theta = theta_path.read_text(encoding="utf-8")
    summary_rows: list[dict[str, object]] = []
    try:
        for seed in args.seeds:
            seed_dir = args.out_dir / f"seed_{seed}"
            seed_dir.mkdir(parents=True, exist_ok=True)
            artifact = seed_dir / "full_aif_ops.npz"
            cmd = cartpole_online_full_aif_algorithm1_cmd(
                episodes=args.episodes,
                steps=args.steps,
                seed=seed,
                hidden=args.hidden,
                ambiguity_scale=args.aif_ambiguity_scale,
                out_dir=seed_dir,
                artifact=artifact,
            )
            print(
                f"Generating long Algorithm-1 op artifact: seed={seed} "
                f"episodes={args.episodes} steps={args.steps}",
                flush=True,
            )
            run_cartpole_command("full-aif", cmd)

            meta, arrays = cartpole_online_load_artifact(artifact)
            terms = list(meta.get("aif_terms", []))
            done_count = sum(1 for term in terms if bool(term.get("done", False)))
            if len(terms) != args.episodes * args.steps:
                raise SystemExit(
                    f"seed={seed} expected {args.episodes * args.steps} terms, got {len(terms)}"
                )
            if done_count < args.episodes:
                raise SystemExit(
                    f"seed={seed} expected at least {args.episodes} episode-boundary done terms, got {done_count}"
                )

            replay_check = run_cmd([
                PY,
                "02_scripts/legacy/check_rtl_trace_legacy.py",
                "--kind",
                "cartpole-online-ops",
                "--artifact",
                str(artifact),
                "--tol",
                "5e-09",
            ])
            print(replay_check.stdout, end="")
            term_check = run_cmd([
                PY,
                "02_scripts/legacy/check_rtl_trace_legacy.py",
                "--kind",
                "cartpole-aif-terms",
                "--artifact",
                str(artifact),
                "--tol",
                "1e-09",
            ])
            print(term_check.stdout, end="")
            machine_trace_json = seed_dir / "full_aif_machine_trace.json"
            machine_trace_csv = seed_dir / "full_aif_machine_trace.csv"
            machine_check = run_cmd([
                PY,
                "02_scripts/legacy/check_rtl_trace_legacy.py",
                "--kind",
                "cartpole-machine-trace",
                "--artifact",
                str(artifact),
                "--json",
                str(machine_trace_json),
            ])
            print(machine_check.stdout, end="")

            hidden = int(meta["hidden"])
            cartpole_online_write_mixed_theta(arrays)

            env_steps_path = seed_dir / "aif_environment_steps.dat"
            env_rtl_csv = seed_dir / "aif_environment_loop_rtl.csv"
            env_step_count = cartpole_online_write_aif_environment_steps(meta, env_steps_path)
            env = os.environ.copy()
            env["VERILATOR_MDIR"] = f"obj_dir/aif_long_env_seed_{seed}"
            env["VERILATOR_BUILD_JOBS"] = env.get("VERILATOR_BUILD_JOBS", "1")
            env["VERILATOR_VERILATE_JOBS"] = env.get("VERILATOR_VERILATE_JOBS", "1")
            run_cmd([
                "./02_scripts/run_test.sh",
                "03_rtl/tb/aif/tb_aif_environment_loop_ops.sv",
                "tb_aif_environment_loop_ops",
                f"-GHIDDEN={hidden}",
                "-GMAX_K=8",
                f"-GSTEPS={env_step_count}",
                "--",
                f"+DATA={env_steps_path}",
                f"+CSV={env_rtl_csv}",
            ], env=env)
            env_check = run_cmd([
                PY,
                "02_scripts/legacy/check_rtl_trace_legacy.py",
                "--kind",
                "cartpole-online-env-loop-rtl",
                "--artifact",
                str(artifact),
                "--csv",
                str(env_rtl_csv),
                "--tol",
                str(args.tol),
            ])
            print(env_check.stdout, end="")

            audit_ops_path = seed_dir / "aif_learning_audit_ops.dat"
            audit_expected_path = seed_dir / "aif_learning_audit_expected.csv"
            audit_path = seed_dir / "aif_learning_audit.csv"
            audit_rtl_csv = seed_dir / "aif_learning_audit_rtl.csv"
            audit_op_count = cartpole_online_generate_learning_audit(
                meta,
                arrays,
                audit_ops_path,
                audit_expected_path,
                audit_path,
            )
            cartpole_online_write_mixed_theta(arrays)
            env = os.environ.copy()
            env["VERILATOR_MDIR"] = f"obj_dir/aif_long_audit_seed_{seed}"
            env["VERILATOR_BUILD_JOBS"] = env.get("VERILATOR_BUILD_JOBS", "1")
            env["VERILATOR_VERILATE_JOBS"] = env.get("VERILATOR_VERILATE_JOBS", "1")
            run_cmd([
                "./02_scripts/run_test.sh",
                "03_rtl/tb/aif/tb_aif_engine_top_ops.sv",
                "tb_aif_engine_top_ops",
                f"-GHIDDEN={hidden}",
                "-GMAX_K=8",
                f"-GOPS={audit_op_count}",
                "--",
                f"+DATA={audit_ops_path}",
                f"+CSV={audit_rtl_csv}",
            ], env=env)
            audit_check = run_cmd([
                PY,
                "02_scripts/legacy/check_rtl_trace_legacy.py",
                "--kind",
                "cartpole-online-learning-audit-rtl",
                "--csv",
                str(audit_rtl_csv),
                "--expected",
                str(audit_expected_path),
                "--audit",
                str(audit_path),
                "--tol",
                str(args.tol),
                "--min-delta",
                str(args.min_delta),
            ])
            print(audit_check.stdout, end="")

            summary_rows.append({
                "seed": seed,
                "episodes": args.episodes,
                "steps_per_episode": args.steps,
                "aif_terms": len(terms),
                "done_terms": done_count,
                "env_steps": env_step_count,
                "audit_ops": audit_op_count,
                "artifact": rel(artifact),
                "machine_trace_json": rel(machine_trace_json),
                "machine_trace_csv": rel(machine_trace_csv),
                "env_rtl_csv": rel(env_rtl_csv),
                "audit_rtl_csv": rel(audit_rtl_csv),
            })
            print(
                f"PASS long replay seed={seed}: terms={len(terms)} "
                f"done_terms={done_count} env_steps={env_step_count} audit_ops={audit_op_count}"
            )
    finally:
        theta_path.write_text(original_theta, encoding="utf-8")

    summary_path = args.out_dir / "summary.csv"
    write_summary(summary_path, summary_rows)
    print(f"PASS long Algorithm-1 replay sweep; saved summary: {rel(summary_path)}")


def aif_scalar_terms_rtl_main() -> None:
    parser = argparse.ArgumentParser(description="Replay Algorithm-1 scalar terms through RTL.")
    parser.add_argument("--artifact", type=Path, default=ROOT / "runs" / "full_aif_algorithm1_ops" / "full_aif_ops.npz")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "full_aif_algorithm1_ops")
    parser.add_argument("--tol", type=float, default=2e-05)
    parser.add_argument("--generate", action="store_true", help="generate a compact Algorithm-1-mode full-AIF artifact before RTL replay")
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--hidden", type=int, default=4)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.generate:
        cmd = [
            "--episodes", "1",
            "--hidden", str(args.hidden),
            "--device", "cpu",
            "--value-backend", "pc",
            "--policy-backend", "pc",
            "--transition-backend", "pc",
            "--observation-backend", "pc",
            "--pc-value-substrate", "online",
            "--pc-policy-substrate", "online",
            "--pc-transition-substrate", "online",
            "--pc-observation-substrate", "online",
            "--pc-optimizer", "online",
            "--pc-query", "2",
            "--pc-infer", "2",
            "--pc-learn", "1",
            "--no-adaptive-inference",
            "--continuous-pc-state",
            "--max-steps-per-episode", str(args.steps),
            "--infotime", "1",
            "--aif-target-mode", "algorithm1",
            "--aif-ambiguity-scale", "0.01",
            "--out-csv", str(args.out_dir / "full_aif_trace.csv"),
            "--export-op-artifact", str(args.artifact),
            "--export-op-csv", str(args.out_dir / "full_aif_ops.csv"),
        ]
        print("Generating compact Algorithm-1-mode full-AIF op artifact...", flush=True)
        run_cartpole_command("full-aif", cmd)

    meta, _ = cartpole_online_load_artifact(args.artifact)
    term_check = run_cmd([
        PY,
        "02_scripts/legacy/check_rtl_trace_legacy.py",
        "--kind",
        "cartpole-aif-terms",
        "--artifact",
        str(args.artifact),
        "--tol",
        "1e-09",
    ])
    print(term_check.stdout, end="")

    data_path = args.out_dir / "aif_scalar_terms.dat"
    rtl_csv = args.out_dir / "aif_scalar_terms_rtl.csv"
    row_count = cartpole_online_write_aif_scalar_terms(meta, data_path)
    env = os.environ.copy()
    env["VERILATOR_MDIR"] = "obj_dir/aif_scalar_terms"
    env["VERILATOR_BUILD_JOBS"] = env.get("VERILATOR_BUILD_JOBS", "1")
    env["VERILATOR_VERILATE_JOBS"] = env.get("VERILATOR_VERILATE_JOBS", "1")
    run_cmd([
        "./02_scripts/run_test.sh",
        "03_rtl/tb/aif/tb_aif_scalar_terms.sv",
        "tb_aif_scalar_terms",
        f"-GROWS={row_count}",
        "--",
        f"+DATA={data_path}",
        f"+CSV={rtl_csv}",
    ], env=env)
    check = run_cmd([
        PY,
        "02_scripts/legacy/check_rtl_trace_legacy.py",
        "--kind",
        "cartpole-aif-scalar-rtl",
        "--artifact",
        str(args.artifact),
        "--csv",
        str(rtl_csv),
        "--tol",
        str(args.tol),
    ])
    print(check.stdout, end="")
    print(f"Saved AIF scalar RTL trace: {rel(rtl_csv)}")


def cartpole_online_top_rtl_main() -> None:
    parser = argparse.ArgumentParser(description="Replay full-AIF value/policy/transition ops through online_pc_engine_top.")
    parser.add_argument("--artifact", type=Path, default=ROOT / "runs" / "full_aif_ops" / "full_aif_ops.npz")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "full_aif_ops")
    parser.add_argument("--tol", type=float, default=2e-03)
    parser.add_argument("--generate", action="store_true", help="generate a compact full-AIF artifact before RTL replay")
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--hidden", type=int, default=4)
    parser.add_argument("--kernels", nargs="+", choices=["encoder", "decoder", "value", "policy", "transition"], default=None)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.generate:
        cmd = [
            "--episodes",
            "1",
            "--hidden",
            str(args.hidden),
            "--device",
            "cpu",
            "--value-backend",
            "pc",
            "--policy-backend",
            "pc",
            "--transition-backend",
            "pc",
            "--observation-backend",
            "pc",
            "--pc-value-substrate",
            "online",
            "--pc-policy-substrate",
            "online",
            "--pc-transition-substrate",
            "online",
            "--pc-observation-substrate",
            "online",
            "--pc-optimizer",
            "online",
            "--pc-query",
            "2",
            "--pc-infer",
            "2",
            "--pc-learn",
            "1",
            "--no-adaptive-inference",
            "--continuous-pc-state",
            "--max-steps-per-episode",
            str(args.steps),
            "--infotime",
            "1",
            "--out-csv",
            str(args.out_dir / "full_aif_trace.csv"),
            "--export-op-artifact",
            str(args.artifact),
            "--export-op-csv",
            str(args.out_dir / "full_aif_ops.csv"),
        ]
        print("Generating compact full-AIF op artifact...", flush=True)
        run_cartpole_command("full-aif", cmd)

    meta, arrays = cartpole_online_load_artifact(args.artifact)
    kernels = args.kernels
    if kernels is None:
        kernels = []
        if bool(meta.get("has_encoder", False)):
            kernels.append("encoder")
        if bool(meta.get("has_decoder", False)):
            kernels.append("decoder")
        kernels.extend(["value", "policy"])
        if bool(meta.get("has_transition", False)):
            kernels.append("transition")
    if "transition" in kernels and not bool(meta.get("has_transition", False)):
        raise SystemExit("artifact does not contain transition ops")
    if "encoder" in kernels and not bool(meta.get("has_encoder", False)):
        raise SystemExit("artifact does not contain encoder ops")
    if "decoder" in kernels and not bool(meta.get("has_decoder", False)):
        raise SystemExit("artifact does not contain decoder ops")

    replay_check = run_cmd([
        PY,
        "02_scripts/legacy/check_rtl_trace_legacy.py",
        "--kind",
        "cartpole-online-ops",
        "--artifact",
        str(args.artifact),
        "--tol",
        "5e-09",
    ])
    print(replay_check.stdout, end="")

    hidden = int(meta["hidden"])
    theta_path = ROOT / "03_rtl" / "includes" / "theta_init_pkg.sv"
    original_theta = theta_path.read_text(encoding="utf-8")
    try:
        for kernel in kernels:
            k0, k1, k2, transition_acts = cartpole_online_kernel_shape(kernel, hidden)
            ops_path = args.out_dir / f"{kernel}_top_ops.dat"
            rtl_csv = args.out_dir / f"{kernel}_top_ops_rtl.csv"
            op_count = cartpole_online_write_kernel_ops(meta, kernel, ops_path)
            cartpole_online_write_kernel_theta(arrays, kernel)
            env = os.environ.copy()
            env["VERILATOR_MDIR"] = f"obj_dir/online_engine_top_{kernel}_ops"
            run_cmd([
                "./02_scripts/run_test.sh",
                "03_rtl/tb/online/tb_online_engine_top_ops.sv",
                "tb_online_engine_top_ops",
                f"-GK0={k0}",
                f"-GK1={k1}",
                f"-GK2={k2}",
                f"-GMAX_K={max(8, k0, k1, k2)}",
                f"-GOPS={op_count}",
                f"-GTRANSITION_ACTS={1 if transition_acts else 0}",
                "--",
                f"+DATA={ops_path}",
                f"+CSV={rtl_csv}",
            ], env=env)
            check = run_cmd([
                PY,
                "02_scripts/legacy/check_rtl_trace_legacy.py",
                "--kind",
                "cartpole-online-top-rtl",
                "--artifact",
                str(args.artifact),
                "--csv",
                str(rtl_csv),
                "--kernel",
                kernel,
                "--tol",
                str(args.tol),
            ])
            print(check.stdout, end="")
            print(f"Saved online engine top {kernel} RTL trace: {rel(rtl_csv)}")
    finally:
        theta_path.write_text(original_theta, encoding="utf-8")


def cartpole_online_value_rtl_main() -> None:
    parser = argparse.ArgumentParser(description="Replay exported CartPole online value ops in RTL.")
    parser.add_argument("--artifact", type=Path, default=ROOT / "runs" / "cartpole_online_ops" / "cartpole_online_ops.npz")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "cartpole_online_ops")
    parser.add_argument("--tol", type=float, default=5e-04)
    parser.add_argument("--generate", action="store_true", help="generate a compact CartPole online artifact before RTL replay")
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--hidden", type=int, default=8)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.generate:
        cmd = [
            PY,
            "01_python_rtl/run_cartpole_millidge.py",
            "online",
            "--episodes",
            "1",
            "--hidden",
            str(args.hidden),
            "--device",
            "cpu",
            "--pc-query",
            "3",
            "--pc-infer",
            "3",
            "--pc-learn",
            "1",
            "--no-adaptive-inference",
            "--continuous-pc-state",
            "--max-steps-per-episode",
            str(args.steps),
            "--infotime",
            "1",
            "--out-csv",
            str(args.out_dir / "cartpole_online_trace.csv"),
            "--export-op-artifact",
            str(args.artifact),
            "--export-op-csv",
            str(args.out_dir / "cartpole_online_ops.csv"),
        ]
        print("Generating compact CartPole online op artifact...", flush=True)
        print(run_cmd(cmd).stdout, end="")

    meta, arrays = cartpole_online_load_artifact(args.artifact)
    if not bool(meta.get("continuous_state")):
        raise SystemExit("artifact must be generated with --continuous-pc-state for single-pass RTL replay")
    hidden = int(meta["hidden"])
    value_ops_path = args.out_dir / "value_ops.dat"
    rtl_csv = args.out_dir / "value_ops_rtl.csv"
    op_count = cartpole_online_write_value_ops(meta, value_ops_path)

    theta_path = ROOT / "03_rtl" / "includes" / "theta_init_pkg.sv"
    original_theta = theta_path.read_text(encoding="utf-8")
    try:
        cartpole_online_write_value_theta(arrays)
        env = os.environ.copy()
        env["VERILATOR_MDIR"] = "obj_dir/cartpole_online_value_ops"
        run_cmd([
            "./02_scripts/run_test.sh",
            "03_rtl/tb/online/tb_cartpole_online_value_ops.sv",
            "tb_cartpole_online_value_ops",
            "-GK0=2",
            f"-GK1={hidden}",
            "-GK2=4",
            f"-GMAX_K={max(8, hidden)}",
            f"-GOPS={op_count}",
            "--",
            f"+DATA={value_ops_path}",
            f"+CSV={rtl_csv}",
        ], env=env)
        check = run_cmd([
            PY,
            "02_scripts/legacy/check_rtl_trace_legacy.py",
            "--kind",
            "cartpole-online-value-rtl",
            "--artifact",
            str(args.artifact),
            "--csv",
            str(rtl_csv),
            "--tol",
            str(args.tol),
        ])
        print(check.stdout, end="")
        print(f"Saved CartPole online value RTL trace: {rel(rtl_csv)}")
    finally:
        theta_path.write_text(original_theta, encoding="utf-8")


def online_engine_main() -> None:
    parser = argparse.ArgumentParser(description="Run the online engine RTL operation trace.")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "online_engine")
    parser.add_argument("--tol", type=float, default=5e-06)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.out_dir / "online_engine_trace.csv"
    env = os.environ.copy()
    env["VERILATOR_MDIR"] = "obj_dir/online_engine_trace"
    run_cmd([
        "./02_scripts/run_test.sh",
        "03_rtl/tb/online/tb_online_engine_trace.sv",
        "tb_online_engine_trace",
        "--",
        f"+CSV={csv_path}",
    ], env=env)
    check = run_cmd([
        PY,
        "02_scripts/legacy/check_rtl_trace_legacy.py",
        "--kind",
        "online-engine",
        "--csv",
        str(csv_path),
        "--tol",
        str(args.tol),
    ])
    print(check.stdout, end="")
    print(f"Saved online engine RTL trace: {rel(csv_path)}")


def online_engine_top_main() -> None:
    parser = argparse.ArgumentParser(description="Run the online engine top-level wrapper smoke trace.")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.out_dir / "online_engine_top_smoke.csv"
    env = os.environ.copy()
    env["VERILATOR_MDIR"] = "obj_dir/online_engine_top_smoke"
    run_cmd([
        "./02_scripts/run_test.sh",
        "03_rtl/tb/online/tb_online_engine_top_smoke.sv",
        "tb_online_engine_top_smoke",
        "--",
        f"+CSV={csv_path}",
    ], env=env)
    print(f"Saved online engine top smoke trace: {rel(csv_path)}")


def mortality_reset_rtl_main() -> None:
    parser = argparse.ArgumentParser(description="Verify state reset preserves learned synapses while rst_n restores birth weights.")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.out_dir / "mortality_clean_reset.csv"
    env = os.environ.copy()
    env["VERILATOR_MDIR"] = "obj_dir/mortality_clean_reset"
    env["VERILATOR_BUILD_JOBS"] = env.get("VERILATOR_BUILD_JOBS", "1")
    env["VERILATOR_VERILATE_JOBS"] = env.get("VERILATOR_VERILATE_JOBS", "1")
    run_cmd([
        "./02_scripts/run_test.sh",
        "03_rtl/tb/aif/tb_mortality_clean_reset.sv",
        "tb_mortality_clean_reset",
        "--",
        f"+CSV={csv_path}",
    ], env=env)
    print(f"PASS mortality-clean reset contract; saved trace: {rel(csv_path)}")


def synth_sanity_main() -> None:
    parser = argparse.ArgumentParser(description="Lint/Yosys sanity for the small Algorithm-1 RTL substrate.")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "synth")
    parser.add_argument("--top", default="aif_environment_loop_top")
    parser.add_argument("--hidden", type=int, default=4)
    parser.add_argument("--max-k", type=int, default=8)
    parser.add_argument("--full-yosys", action="store_true", help="Run Yosys elaboration/check after sv2v conversion. This can be slow.")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["LC_ALL"] = "C"
    env["LANG"] = "C"
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    env.setdefault("VECLIB_MAXIMUM_THREADS", "1")

    hardfloat_sources = [
        "HardFloat/source/HardFloat_primitives.v",
        "HardFloat/source/HardFloat_consts.vi",
        "HardFloat/source/HardFloat_localFuncs.vi",
        "HardFloat/source/HardFloat_rawFN.v",
        "HardFloat/source/addRecFN.v",
        "HardFloat/source/compareRecFN.v",
        "HardFloat/source/divSqrtRecFN_small.v",
        "HardFloat/source/fNToRecFN.v",
        "HardFloat/source/iNToRecFN.v",
        "HardFloat/source/isSigNaNRecFN.v",
        "HardFloat/source/mulAddRecFN.v",
        "HardFloat/source/mulRecFN.v",
        "HardFloat/source/recFNToFN.v",
        "HardFloat/source/recFNToIN.v",
        "HardFloat/source/recFNToRecFN.v",
        "HardFloat/source/8086-SSE/HardFloat_specialize.v",
    ]
    rtl_sources = [
        "03_rtl/hf_mac32.sv",
        "03_rtl/activation_relu32.sv",
        "03_rtl/nc_neuralcomputer.sv",
        "03_rtl/online_pc_engine_top.sv",
        "03_rtl/aif_scalar_terms.sv",
        "03_rtl/aif_engine_top.sv",
        "03_rtl/aif_environment_loop_top.sv",
    ]
    verilator_log = args.out_dir / "aif_environment_loop_verilator_lint.log"
    sv2v_log = args.out_dir / "aif_environment_loop_sv2v.log"
    sv2v_out = args.out_dir / "aif_environment_loop_sv2v.v"
    yosys_log = args.out_dir / "aif_environment_loop_yosys.log"
    summary_path = args.out_dir / "aif_environment_loop_synth_sanity.md"

    def run_capture(cmd: list[str], log_path: Path) -> int:
        result = subprocess.run(cmd, cwd=ROOT, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        log_path.write_text(result.stdout, encoding="utf-8")
        return int(result.returncode)

    verilator = shutil.which("verilator")
    if verilator is None:
        verilator_status = "SKIP: verilator not found"
        verilator_rc = 127
        verilator_log.write_text("verilator not found in PATH\n", encoding="utf-8")
    else:
        verilator_cmd = [
            verilator,
            "-sv",
            "--lint-only",
            "-DSYNTH_SANITY_ZERO_THETA",
            "-Wno-fatal",
            "-Wno-TIMESCALEMOD", "-Wno-WIDTHTRUNC", "-Wno-WIDTHEXPAND", "-Wno-DECLFILENAME",
            "-Wno-GENUNNAMED", "-Wno-VARHIDDEN", "-Wno-PROCASSINIT", "-Wno-UNUSEDSIGNAL",
            "-Wno-UNOPTFLAT", "-Wno-UNSIGNED", "-Wno-UNDRIVEN", "-Wno-LATCH", "-Wno-WIDTHCONCAT",
            "-IHardFloat/source",
            "-IHardFloat/source/8086-SSE",
            f"-GHIDDEN={args.hidden}",
            f"-GMAX_K={args.max_k}",
            *hardfloat_sources,
            *rtl_sources,
            "--top-module",
            args.top,
        ]
        verilator_rc = run_capture(verilator_cmd, verilator_log)
        verilator_status = "PASS" if verilator_rc == 0 else f"FAIL rc={verilator_rc}"

    sv2v = shutil.which("sv2v")
    if sv2v is None:
        sv2v_status = "SKIP: sv2v not found in PATH"
        sv2v_rc = 127
        sv2v_log.write_text("sv2v not found in PATH\n", encoding="utf-8")
    else:
        sv2v_cmd = [
            sv2v,
            "-DSYNTH_SANITY_ZERO_THETA",
            "-IHardFloat/source",
            "-IHardFloat/source/8086-SSE",
            *hardfloat_sources,
            *rtl_sources,
            f"--top={args.top}",
            f"--write={sv2v_out}",
        ]
        sv2v_rc = run_capture(sv2v_cmd, sv2v_log)
        sv2v_status = "PASS" if sv2v_rc == 0 else f"FAIL rc={sv2v_rc}"

    yosys = shutil.which("yosys")
    if not args.full_yosys:
        yosys_status = "SKIP: pass --full-yosys for slow Yosys elaboration"
        yosys_rc = 0
        yosys_log.write_text("Skipped by default. Re-run with --full-yosys for Yosys elaboration/check.\n", encoding="utf-8")
    elif yosys is None:
        yosys_status = "SKIP: yosys not found in PATH"
        yosys_rc = 127
        yosys_log.write_text("yosys not found in PATH\n", encoding="utf-8")
    elif sv2v_rc != 0:
        yosys_status = "SKIP: sv2v conversion failed"
        yosys_rc = 1
        yosys_log.write_text("Skipped because sv2v conversion failed.\n", encoding="utf-8")
    else:
        yosys_cmd = [
            yosys,
            "-p",
            f"read_verilog {rel(sv2v_out)}; hierarchy -check -top {args.top}; proc; check; stat -top {args.top}",
        ]
        yosys_rc = run_capture(yosys_cmd, yosys_log)
        yosys_status = "PASS" if yosys_rc == 0 else f"FAIL rc={yosys_rc}"

    yosys_cell_lines: list[str] = []
    if yosys_log.exists():
        for line in yosys_log.read_text(encoding="utf-8", errors="replace").splitlines():
            stripped = line.strip()
            if stripped.startswith("Number of cells:") or stripped.startswith("Number of wires:") or stripped.startswith("Number of wire bits:"):
                yosys_cell_lines.append(stripped)

    summary = [
        "# AIF Environment Loop Synthesis Sanity",
        "",
        f"Top: `{args.top}`",
        f"Parameters: `HIDDEN={args.hidden}`, `MAX_K={args.max_k}`",
        "",
        f"Verilator lint: **{verilator_status}**",
        f"sv2v conversion: **{sv2v_status}**",
        f"Yosys check/stat: **{yosys_status}**",
        "",
        "Logs:",
        f"- `{rel(verilator_log)}`",
        f"- `{rel(sv2v_log)}`",
        f"- `{rel(sv2v_out)}`",
        f"- `{rel(yosys_log)}`",
    ]
    if yosys_cell_lines:
        summary.extend(["", "Yosys stat extract:", "```text", *yosys_cell_lines[-10:], "```"])
    summary_path.write_text("\n".join(summary) + "\n", encoding="utf-8")
    print(f"Verilator lint: {verilator_status}")
    print(f"sv2v conversion: {sv2v_status}")
    print(f"Yosys check/stat: {yosys_status}")
    print(f"Saved synthesis sanity summary: {rel(summary_path)}")

    if verilator_rc != 0:
        raise SystemExit(1)
    if sv2v_rc != 0:
        raise SystemExit(1)
    if args.full_yosys and yosys is not None and yosys_rc != 0:
        raise SystemExit(1)


SWEEPS = {
    '256-smoke': smoke_256_main,
    'aif-algorithm1-step': aif_algorithm1_step_rtl_main,
    'aif-engine-top': aif_engine_top_rtl_main,
    'aif-engine-top-scalar': aif_engine_top_scalar_rtl_main,
    'aif-environment-loop': aif_environment_loop_rtl_main,
    'aif-learning-audit': aif_learning_audit_rtl_main,
    'aif-long-replay': aif_long_replay_rtl_main,
    'aif-scalar-terms': aif_scalar_terms_rtl_main,
    'cartpole-online-value': cartpole_online_value_rtl_main,
    'contract': contract_main,
    'deep-scheduler': deep_scheduler_main,
    'four-layer': four_layer_main,
    'frozen-env': frozen_env_main,
    'kernel-bridge': kernel_bridge_main,
    'layer-contract': layer_contract_main,
    'mortality-reset': mortality_reset_rtl_main,
    'network': network_main,
    'online-engine': online_engine_main,
    'online-engine-top': online_engine_top_main,
    'online-engine-top-mixed': cartpole_online_mixed_top_rtl_main,
    'online-engine-top-ops': cartpole_online_top_rtl_main,
    'primitive': primitive_main,
    'runner-batch': runner_batch_main,
    'runner-persistent': runner_persistent_main,
    'runner-update': runner_update_main,
    'supervised': supervised_grid_main,
    'supervised-fixed': supervised_fixed_main,
    'supervised-grid': supervised_grid_main,
    'synth-sanity': synth_sanity_main,
    'task-shape': task_shape_main,
}
NO_ARG_SWEEPS = {
    'frozen-env',
    'network',
    'primitive',
    'runner-batch',
    'runner-persistent',
    'runner-update',
    'supervised',
    'supervised-fixed',
    'supervised-grid',
    'task-shape',
}

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run one RTL sweep; remaining args are passed through.",
        add_help=False,
    )
    parser.add_argument("--suite", required=True, choices=sorted(SWEEPS))
    if len(sys.argv) == 1 or sys.argv[1:] in (["-h"], ["--help"]):
        parser.print_help()
        return
    args, rest = parser.parse_known_args()
    if args.suite in NO_ARG_SWEEPS and any(arg in ("-h", "--help") for arg in rest):
        print(f"usage: {Path(sys.argv[0]).name} --suite {args.suite}")
        print("\nThis suite does not define additional command-line options.")
        return
    old_argv = sys.argv[:]
    try:
        sys.argv = [old_argv[0], *rest]
        SWEEPS[args.suite]()
    finally:
        sys.argv = old_argv


if __name__ == "__main__":
    main()
