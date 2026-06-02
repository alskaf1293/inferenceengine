#!/usr/bin/env python3
"""Consolidated RTL sweep runners.

Each suite below is ordinary Python code adapted from the former exp_rtl_* scripts.
Use --suite to select the sweep; remaining arguments are passed to that suite.
"""

from __future__ import annotations

import argparse
import csv
import os
import random
import struct
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import gymnasium as gym
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "01_python_rtl"))
from run_cartpole_millidge import (
    ACTION_SIZE as CARTPOLE_ACTION_SIZE,
    STATE_SIZE as CARTPOLE_STATE_SIZE,
    BPPolicyModel,
    BPValueModel,
    PCValueModel,
)
from run_mujoco import (
    Actor,
    PCTickCritic,
    Transition,
    set_seed,
    td3_target,
)

ROOT = Path(__file__).resolve().parents[1]
PY = '/home/gregoryv/miniconda3/envs/dsl2/bin/python'
ACT_ID = {'linear': 0, 'relu': 1, 'tanh': 2, 'sigmoid': 3}


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT))


def run_cmd(cmd: list[str], env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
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
    run_cmd(['./02_scripts/run_test.sh', '03_rtl/tb/tb_supervised_grid_trace.sv', 'tb_supervised_grid_trace', *dims, '--', f'+CSV={csv_path}', *knobs])
    max_abs = parse_max_abs(run_cmd([PY, '02_scripts/check_rtl_trace.py', '--kind', 'supervised-grid', '--csv', str(csv_path), *check_dims, *check_knobs]).stdout)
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
        tb = '03_rtl/tb/tb_supervised_sequence_file_trace.sv'
        top = 'tb_supervised_sequence_file_trace'
        generics = [*base_dims, f'-GUPDATES={case.updates}', f'-GSAMPLES_PER_UPDATE={case.samples_per_update}']
        check_dims = ['--updates', str(case.updates), '--samples-per-update', str(case.samples_per_update)]
        check_kind = 'supervised-sequence'
        epoch_knob = []
    else:
        tb = '03_rtl/tb/tb_supervised_file_trace.sv'
        top = 'tb_supervised_file_trace'
        generics = [*base_dims, f'-GNUM_SAMPLES={case.samples}']
        check_dims = ['--samples', str(case.samples), '--epochs', str(case.epochs)]
        check_kind = 'supervised-file'
        epoch_knob = [f'+EPOCHS={case.epochs}']
    run_cmd(['./02_scripts/run_test.sh', tb, top, *generics, '--', f'+DATA={data_path}', f'+CSV={csv_path}', *epoch_knob, *knobs])
    max_abs = parse_max_abs(run_cmd([PY, '02_scripts/check_rtl_trace.py', '--kind', check_kind, '--csv', str(csv_path), '--data', str(data_path), *check_base, *check_dims, *check_knobs]).stdout)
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
        verilator_args = ['./02_scripts/run_test.sh', '03_rtl/tb/tb_neuron_tick_trace.sv', 'tb_neuron_tick_trace', f'-GACT_ID={case.act_id}', f'-GCLAMP_HARD_PARAM={(1 if case.clamp_hard else 0)}', '--', f'+CSV={csv_path}']
        if case.x_set:
            verilator_args.append('+XSET=1')
        run_cmd(verilator_args)
        check_args = [PY, '02_scripts/check_rtl_trace.py', '--kind', 'neuron-tick', '--csv', str(csv_path), '--act', case.act, '--tol', str(case.tol)]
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
        args = ['./02_scripts/run_test.sh', '03_rtl/tb/tb_neuron_contract_trace.sv', 'tb_neuron_contract_trace', f'-GN={case.n}', f'-GM={case.m}', f'-GACT_ID={ACT_ID[case.act]}', f'-GCLAMP_HARD_PARAM={(1 if case.clamp_hard else 0)}', '--', f'+CSV={csv_path}']
        if case.x_set:
            args.append('+XSET=1')
        run_cmd(args, env=env)
    check = [PY, '02_scripts/check_rtl_trace.py', '--kind', 'neuron-contract', '--csv', str(csv_path), '--n', str(case.n), '--m', str(case.m), '--act', case.act, '--tol', str(tol)]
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
        run_cmd(['./02_scripts/run_test.sh', '03_rtl/tb/tb_layer_contract_trace.sv', 'tb_layer_contract_trace', f'-GK={case.k}', f'-GN={case.n}', f'-GM={case.m}', f'-GACT_ID={ACT_ID[case.act]}', '--', f'+CSV={csv_path}'], env=env)
    max_abs = parse_max_abs(run_cmd([PY, '02_scripts/check_rtl_trace.py', '--kind', 'layer-contract', '--csv', str(csv_path), '--k', str(case.k), '--n', str(case.n), '--m', str(case.m), '--act', case.act, '--tol', str(tol)]).stdout)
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
        run_cmd(['./02_scripts/run_test.sh', '03_rtl/tb/tb_network_tick_trace.sv', 'tb_network_tick_trace', f'-GACT0_ID={ACT_ID[act0]}', f'-GACT1_ID={ACT_ID[act1]}', f'-GACT2_ID={ACT_ID[act2]}', '--', f'+CSV={csv_path}', f'+ALPHA={case.alpha}', f'+GAMMA={case.gamma}'])
        max_abs = parse_max_abs(run_cmd([PY, '02_scripts/check_rtl_trace.py', '--kind', 'network-tick', '--csv', str(csv_path), '--tol', str(case.tol), '--act-lut', *case.act_lut, '--alpha', str(case.alpha), '--gamma', str(case.gamma)]).stdout)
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
        run_cmd(['./02_scripts/run_test.sh', '03_rtl/tb/tb_supervised_fixed_trace.sv', 'tb_supervised_fixed_trace', '--', f'+CSV={csv_path}', f'+EPOCHS={case.epochs}', f'+INFER_TICKS={case.infer_ticks}', f'+LEARN_TICKS={case.learn_ticks}', f'+EVAL_TICKS={case.eval_ticks}', f'+ALPHA={case.alpha}', f'+GAMMA={case.gamma}'])
        max_abs = parse_max_abs(run_cmd([PY, '02_scripts/check_rtl_trace.py', '--kind', 'supervised-fixed', '--csv', str(csv_path), '--tol', str(case.tol), '--epochs', str(case.epochs), '--infer-ticks', str(case.infer_ticks), '--learn-ticks', str(case.learn_ticks), '--eval-ticks', str(case.eval_ticks), '--alpha', str(case.alpha), '--gamma', str(case.gamma)]).stdout)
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
        run_cmd(['./02_scripts/run_test.sh', '03_rtl/tb/tb_deep_scheduler_trace.sv', 'tb_deep_scheduler_trace', f'-GH={h}', '--', f'+CSV={csv_path}'], env=env)
    max_abs = parse_max_abs(run_cmd([PY, '02_scripts/check_rtl_trace.py', '--kind', 'deep-scheduler', '--csv', str(csv_path), '--h', str(h), '--tol', str(tol)]).stdout)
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
        run_cmd(['./02_scripts/run_test.sh', '03_rtl/tb/tb_supervised_file_trace.sv', 'tb_supervised_file_trace', f'-GK0={runner_update_CASE.k0}', f'-GK1={runner_update_CASE.k1}', f'-GK2={runner_update_CASE.k2}', f'-GNUM_SAMPLES={runner_update_CASE.samples_per_update}', '--', f'+DATA={data_path}', f'+CSV={csv_path}', '+EPOCHS=1', f'+INFER_TICKS={runner_update_CASE.infer_ticks}', f'+LEARN_TICKS={runner_update_CASE.learn_ticks}', f'+EVAL_TICKS={runner_update_CASE.eval_ticks}', f'+ALPHA={runner_update_CASE.alpha}', f'+GAMMA={runner_update_CASE.gamma}'])
        max_abs = parse_max_abs(run_cmd([PY, '02_scripts/check_rtl_trace.py', '--kind', 'supervised-file', '--csv', str(csv_path), '--data', str(data_path), '--k0', str(runner_update_CASE.k0), '--k1', str(runner_update_CASE.k1), '--k2', str(runner_update_CASE.k2), '--samples', str(runner_update_CASE.samples_per_update), '--epochs', '1', '--infer-ticks', str(runner_update_CASE.infer_ticks), '--learn-ticks', str(runner_update_CASE.learn_ticks), '--eval-ticks', str(runner_update_CASE.eval_ticks), '--alpha', str(runner_update_CASE.alpha), '--gamma', str(runner_update_CASE.gamma), '--tol', str(runner_update_CASE.tol)]).stdout)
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
four_layer_DATA_KINDS = {'synthetic': 'synthetic', 'halfcheetah_q': 'halfcheetah_q', 'halfcheetah_aif': 'halfcheetah_aif'}

def four_layer_build_cases(widths: list[int], data_kinds: list[str]) -> list[four_layer_Case]:
    cases = []
    for width in widths:
        for data_kind in data_kinds:
            if data_kind == 'synthetic':
                name = f'halfcheetah_shape_synthetic_1_{width}_{width}_23'
                kind = 'synthetic'
            elif data_kind == 'halfcheetah_q':
                name = f'halfcheetah_q_td_batch_1_{width}_{width}_23'
                kind = 'halfcheetah_q'
            elif data_kind == 'halfcheetah_aif':
                name = f'halfcheetah_aif_td_batch_1_{width}_{width}_23'
                kind = 'halfcheetah_aif'
            else:
                raise ValueError(f'unknown data kind {data_kind}')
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

def four_layer_make_halfcheetah_data(path: Path, critic_semantics: str, hidden: int) -> None:
    seed = 42
    set_seed(seed)
    device = torch.device('cpu')
    env = gym.make('HalfCheetah-v5')
    obs, _ = env.reset(seed=seed)
    env.action_space.seed(seed)
    obs_dim = int(np.prod(env.observation_space.shape))
    act_dim = int(np.prod(env.action_space.shape))
    action_low = np.asarray(env.action_space.low, dtype=np.float32)
    action_high = np.asarray(env.action_space.high, dtype=np.float32)
    action_scale = action_high
    action_scale_t = torch.as_tensor(action_scale, dtype=torch.float32, device=device).unsqueeze(0)
    actor_target = Actor(obs_dim, act_dim, hidden, action_scale).to(device)
    signed_efe = critic_semantics == 'aif'
    value_scale = 1.0
    critic1_target = PCTickCritic(obs_dim, act_dim, hidden, 0.2, 20, value_scale, signed_efe).to(device)
    critic2_target = PCTickCritic(obs_dim, act_dim, hidden, 0.2, 20, value_scale, signed_efe).to(device)
    replay: list[Transition] = []
    while len(replay) < 96:
        action = env.action_space.sample()
        next_obs, reward, terminated, truncated, _ = env.step(action.astype(np.float32))
        done = bool(terminated or truncated)
        replay.append(Transition(state=np.asarray(obs, dtype=np.float32), action=np.asarray(action, dtype=np.float32), reward=float(reward), next_state=np.asarray(next_obs, dtype=np.float32), done=done))
        obs = env.reset(seed=seed + len(replay))[0] if done else next_obs
    env.close()
    args = SimpleNamespace(critic_semantics=critic_semantics, discount=0.99, policy_noise=0.2, noise_clip=0.5)
    rng = np.random.default_rng(seed + (300 if signed_efe else 250))
    rows = []
    for _ in range(four_layer_UPDATES):
        indices = rng.choice(len(replay), size=four_layer_SAMPLES_PER_UPDATE, replace=False)
        batch = [replay[int(i)] for i in indices]
        states = torch.as_tensor(np.stack([t.state for t in batch]), dtype=torch.float32, device=device)
        actions = torch.as_tensor(np.stack([t.action for t in batch]), dtype=torch.float32, device=device)
        rewards = torch.as_tensor([[t.reward] for t in batch], dtype=torch.float32, device=device)
        next_states = torch.as_tensor(np.stack([t.next_state for t in batch]), dtype=torch.float32, device=device)
        dones = torch.as_tensor([[t.done] for t in batch], dtype=torch.float32, device=device)
        with torch.no_grad():
            noise = torch.randn_like(actions) * args.policy_noise
            noise = noise.clamp(-args.noise_clip, args.noise_clip)
            next_actions = (actor_target(next_states) + noise).clamp(-action_scale_t, action_scale_t)
            targets = td3_target(args, critic1_target, critic2_target, next_states, next_actions, rewards, dones)
        target_raw = -targets if signed_efe else targets
        target_norm = (target_raw / value_scale).cpu().numpy().astype(np.float64)
        inputs = torch.cat([states, actions], dim=1).cpu().numpy().astype(np.float64)
        rows.append(np.concatenate([inputs, target_norm], axis=1))
    data = np.vstack(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, data, fmt='%.9g')

def four_layer_make_data(case: four_layer_Case, data_path: Path) -> None:
    if case.data_kind == 'synthetic':
        four_layer_make_synthetic_data(data_path)
    elif case.data_kind == 'halfcheetah_q':
        four_layer_make_halfcheetah_data(data_path, 'q', case.k1)
    elif case.data_kind == 'halfcheetah_aif':
        four_layer_make_halfcheetah_data(data_path, 'aif', case.k1)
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
        run_cmd(['./02_scripts/run_test.sh', '03_rtl/tb/tb_supervised_sequence_file_trace4.sv', 'tb_supervised_sequence_file_trace4', f'-GK0={four_layer_K0}', f'-GK1={case.k1}', f'-GK2={case.k2}', f'-GK3={four_layer_K3}', f'-GMAX_K={max_k}', f'-GUPDATES={four_layer_UPDATES}', f'-GSAMPLES_PER_UPDATE={four_layer_SAMPLES_PER_UPDATE}', '--', f'+DATA={data_path}', f'+CSV={csv_path}', f'+INFER_TICKS={four_layer_INFER_TICKS}', f'+LEARN_TICKS={four_layer_LEARN_TICKS}', f'+EVAL_TICKS={four_layer_EVAL_TICKS}', f'+ALPHA={four_layer_ALPHA}', f'+GAMMA={four_layer_GAMMA}'], env=env)
    max_abs = parse_max_abs(run_cmd([PY, '02_scripts/check_rtl_trace.py', '--kind', 'supervised-sequence4', '--csv', str(csv_path), '--data', str(data_path), '--k0', str(four_layer_K0), '--k1', str(case.k1), '--k2', str(case.k2), '--k3', str(four_layer_K3), '--updates', str(four_layer_UPDATES), '--samples-per-update', str(four_layer_SAMPLES_PER_UPDATE), '--infer-ticks', str(four_layer_INFER_TICKS), '--learn-ticks', str(four_layer_LEARN_TICKS), '--eval-ticks', str(four_layer_EVAL_TICKS), '--alpha', str(four_layer_ALPHA), '--gamma', str(four_layer_GAMMA), '--tol', str(four_layer_TOL)]).stdout)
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
    parser.add_argument('--data-kinds', default='synthetic,halfcheetah_q,halfcheetah_aif', help=f"comma-separated data kinds from {','.join(four_layer_DATA_KINDS)}")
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
        result = run_cmd(['./02_scripts/run_test.sh', '03_rtl/tb/tb_four_layer_256_smoke.sv', 'tb_four_layer_256_smoke', '--', f'+CSV={csv_path}'], env=env)
        if result.stdout:
            print(result.stdout, end='')
    result = run_cmd([PY, '02_scripts/check_rtl_trace.py', '--kind', 'four-layer', '--csv', str(csv_path), '--tol', str(args.tol)])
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
    elif case in {"mujoco_pctick_q", "mujoco_pctick_aif"}:
        weights = [data["out_W"], data["fc2_W"], data["fc1_W"]]
        inputs = data["inputs"]
        num_layers = 4
        act_ids = [0, 1, 1, 0]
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
                tb = "03_rtl/tb/tb_kernel_query_trace3.sv"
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
                tb = "03_rtl/tb/tb_kernel_query_trace4.sv"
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
                    "02_scripts/check_rtl_trace.py",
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

def kernel_bridge_mujoco_pctick(out_dir: Path, signed_efe: bool) -> dict[str, object]:
    seed = 42 + int(signed_efe)
    set_seed(seed)
    obs_dim, act_dim, hidden = 17, 6, 16
    gamma_pc = 0.2
    query_ticks = 20
    value_scale = 1.0
    critic = PCTickCritic(obs_dim, act_dim, hidden, gamma_pc, query_ticks, value_scale, signed_efe)
    rng = np.random.default_rng(seed)
    states_np = rng.normal(0.0, 0.5, size=(8, obs_dim)).astype(np.float32)
    actions_np = rng.normal(0.0, 0.3, size=(8, act_dim)).astype(np.float32)
    states = torch.as_tensor(states_np, dtype=torch.float32)
    actions = torch.as_tensor(actions_np, dtype=torch.float32)
    with torch.no_grad():
        legacy_norm, _, _ = critic.tick_query_raw_norm(states, actions)
    inputs = np.concatenate([states_np, actions_np], axis=1).astype(np.float64)
    active = critic.pcnet_query_raw_norm_np(states_np, actions_np) * value_scale
    pcnet = active.copy()
    legacy = legacy_norm.detach().numpy().astype(np.float64) * value_scale
    name = "mujoco_pctick_aif" if signed_efe else "mujoco_pctick_q"
    artifact = out_dir / f"{name}_kernel.npz"
    np.savez(
        artifact,
        states=states_np,
        actions=actions_np,
        inputs=inputs,
        active_outputs=active,
        legacy_tick_outputs=legacy,
        pcnet_outputs=pcnet,
        fc1_W=critic.fc1.weight.detach().numpy(),
        fc1_b=critic.fc1.bias.detach().numpy(),
        fc2_W=critic.fc2.weight.detach().numpy(),
        fc2_b=critic.fc2.bias.detach().numpy(),
        out_W=critic.out.weight.detach().numpy(),
        out_b=critic.out.bias.detach().numpy(),
    )
    return {
        "case": name,
        "active_kernel": "PCTickCritic.pcnet_query_raw_norm_np",
        "pcnet_oracle": "PCTickCritic.pcnet_query_raw_norm_np",
        "legacy_kernel": "PCTickCritic.tick_query_raw_norm",
        "shape": f"1->{hidden}->{hidden}->{obs_dim + act_dim}",
        "samples": len(inputs),
        "ticks": query_ticks,
        "gamma": gamma_pc,
        "scale": value_scale,
        "max_abs_active_vs_pcnet": kernel_bridge_abs_stats(active, pcnet)[0],
        "mean_abs_active_vs_pcnet": kernel_bridge_abs_stats(active, pcnet)[1],
        "max_abs_legacy_vs_pcnet": kernel_bridge_abs_stats(legacy, pcnet)[0],
        "mean_abs_legacy_vs_pcnet": kernel_bridge_abs_stats(legacy, pcnet)[1],
        "artifact": rel(artifact),
    }

def kernel_bridge_main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "pc_kernel_bridge")
    parser.add_argument("--rtl", action="store_true", help="run query-only RTL traces against the frozen kernel artifacts")
    args = parser.parse_args()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        kernel_bridge_cartpole_value(out_dir),
        kernel_bridge_mujoco_pctick(out_dir, signed_efe=False),
        kernel_bridge_mujoco_pctick(out_dir, signed_efe=True),
    ]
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

SWEEPS = {
    '256-smoke': smoke_256_main,
    'contract': contract_main,
    'deep-scheduler': deep_scheduler_main,
    'four-layer': four_layer_main,
    'frozen-env': frozen_env_main,
    'kernel-bridge': kernel_bridge_main,
    'layer-contract': layer_contract_main,
    'network': network_main,
    'primitive': primitive_main,
    'runner-batch': runner_batch_main,
    'runner-persistent': runner_persistent_main,
    'runner-update': runner_update_main,
    'supervised': supervised_grid_main,
    'supervised-fixed': supervised_fixed_main,
    'supervised-grid': supervised_grid_main,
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
