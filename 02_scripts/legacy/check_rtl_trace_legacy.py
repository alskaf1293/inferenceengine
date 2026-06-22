#!/usr/bin/env python3
"""Consolidated RTL trace checkers.

This file replaces the one-off check_* scripts with a single readable CLI.
Each checker keeps its own prefixed oracle functions so the implementation remains inspectable.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "01_python_rtl")
try:
    from pc_network import PCNet3Layer, PCNetNLayer
    from online_pc_engine import OnlinePCEngine, OnlinePCOp, deterministic_ops
except ImportError:
    PCNet3Layer = PCNetNLayer = None
    OnlinePCEngine = OnlinePCOp = deterministic_ops = None

ACT_CHOICES = ['linear', 'relu', 'tanh', 'sigmoid']


def f32(x: float) -> np.float32:
    return np.float32(x)


def phi_pair(x, act: str):
    x = np.asarray(x, dtype=np.float32)
    if act == 'linear':
        return (x.astype(np.float32), np.ones_like(x, dtype=np.float32))
    if act == 'relu':
        return (np.maximum(x, f32(0.0)).astype(np.float32), (x > f32(0.0)).astype(np.float32))
    if act == 'tanh':
        t = np.tanh(x).astype(np.float32)
        return (t, (f32(1.0) - t * t).astype(np.float32))
    if act == 'sigmoid':
        s = (f32(1.0) / (f32(1.0) + np.exp(-x))).astype(np.float32)
        return (s, (s * (f32(1.0) - s)).astype(np.float32))
    raise ValueError(f'unknown activation: {act}')


def read_csv_rows(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open(newline='') as f:
        return list(csv.DictReader(f))


def compare_fields(got_rows, want_rows, fields, tol: float, row_label: str = 'tick') -> None:
    failures = []
    max_abs = 0.0
    for idx, (got, want) in enumerate(zip(got_rows, want_rows), start=1):
        label = int(got[row_label]) if row_label in got else idx
        for field in fields:
            g = float(got[field])
            w = float(want[field])
            err = abs(g - w)
            max_abs = max(max_abs, err)
            if err > tol:
                failures.append((label, field, g, w, err))
    print(f'rows={len(got_rows)} max_abs_error={max_abs:.9g} tol={tol:g}')
    if len(got_rows) != len(want_rows):
        print(f'FAIL row count got={len(got_rows)} expected={len(want_rows)}')
        raise SystemExit(1)
    if failures:
        for label, field, got, want, err in failures[:40]:
            print(f'FAIL {row_label}={label} field={field} got={got:.9g} expected={want:.9g} abs={err:.9g}')
        if len(failures) > 40:
            print(f'... {len(failures) - 40} more failures')
        raise SystemExit(1)


def read_curve(path: str | Path, index_field: str = 'epoch') -> list[tuple[int, float]]:
    return [(int(r[index_field]), float(r['mse'])) for r in read_csv_rows(path)]


def compare_curve(got, want, tol: float, index_name: str = 'epoch') -> None:
    max_abs = 0.0
    failures = []
    for (gi, gm), (wi, wm) in zip(got, want):
        err = abs(gm - wm)
        max_abs = max(max_abs, err)
        if gi != wi or err > tol:
            failures.append((gi, gm, wi, wm, err))
    print(f'rows={len(got)} max_abs_error={max_abs:.9g} tol={tol:g}')
    if len(got) != len(want):
        print(f'FAIL row count got={len(got)} expected={len(want)}')
        raise SystemExit(1)
    if failures:
        for gi, gm, wi, wm, err in failures:
            print(f'FAIL got_{index_name}={gi} got_mse={gm:.9g} expected_{index_name}={wi} expected_mse={wm:.9g} abs={err:.9g}')
        raise SystemExit(1)


def add_learning_args(parser: argparse.ArgumentParser, *, epochs: int | None, infer_ticks: int, learn_ticks: int, eval_ticks: int, alpha: float, gamma: float, tol: float) -> None:
    parser.add_argument('--tol', type=float, default=tol)
    if epochs is not None:
        parser.add_argument('--epochs', type=int, default=epochs)
    parser.add_argument('--infer-ticks', type=int, default=infer_ticks)
    parser.add_argument('--learn-ticks', type=int, default=learn_ticks)
    parser.add_argument('--eval-ticks', type=int, default=eval_ticks)
    parser.add_argument('--alpha', type=float, default=alpha)
    parser.add_argument('--gamma', type=float, default=gamma)


def add_shape_args(parser: argparse.ArgumentParser, *, required: bool, defaults: tuple[int, int, int] = (3, 4, 2)) -> None:
    for name, default in zip(('k0', 'k1', 'k2'), defaults):
        parser.add_argument(f'--{name}', type=int, required=required, default=None if required else default)


# Neuron Tick
# Source: 02_scripts/check_neuron_tick_trace.py
# Compare tb_neuron_tick_trace RTL output against a small Python oracle.
def neuron_tick_f32(x: float) -> np.float32:
    return f32(x)

def neuron_tick_phi_pair(x, act: str):
    return phi_pair(x, act)

def neuron_tick_step(state, x_vec, back_in, alpha=neuron_tick_f32(0.05), gamma=neuron_tick_f32(0.1), act: str='linear', x_set: bool=False, clamp_hard: bool=False, x_obs=neuron_tick_f32(0.6)):
    theta = state['theta'].copy()
    bias = neuron_tick_f32(state['bias'])
    x = neuron_tick_f32(state['x'])
    phi_xup, _ = neuron_tick_phi_pair(np.array([neuron_tick_f32(x_vec[0]), neuron_tick_f32(x_vec[1])], dtype=np.float32), act)
    x_eff = neuron_tick_f32(x_obs) if x_set else x
    mu = neuron_tick_f32(neuron_tick_f32(theta[0] * phi_xup[0]) + neuron_tick_f32(theta[1] * phi_xup[1]))
    mu = neuron_tick_f32(mu + bias)
    eps = neuron_tick_f32(x_eff - mu)
    backsum = neuron_tick_f32(neuron_tick_f32(back_in[0]) + neuron_tick_f32(back_in[1]))
    _, phi_prime = neuron_tick_phi_pair(np.array([x_eff], dtype=np.float32), act)
    back_eff = neuron_tick_f32(phi_prime[0] * backsum)
    back0 = neuron_tick_f32(theta[0] * eps)
    back1 = neuron_tick_f32(theta[1] * eps)
    theta[0] = neuron_tick_f32(theta[0] + neuron_tick_f32(neuron_tick_f32(alpha * eps) * phi_xup[0]))
    theta[1] = neuron_tick_f32(theta[1] + neuron_tick_f32(neuron_tick_f32(alpha * eps) * phi_xup[1]))
    bias = neuron_tick_f32(bias + neuron_tick_f32(alpha * eps))
    x = neuron_tick_f32(x_obs) if clamp_hard and x_set else neuron_tick_f32(x + neuron_tick_f32(gamma * neuron_tick_f32(back_eff - eps)))
    state['theta'] = theta
    state['bias'] = bias
    state['x'] = x
    return {'mu': mu, 'eps': eps, 'backsum': backsum, 'back0': back0, 'back1': back1, 'theta0': theta[0], 'theta1': theta[1], 'bias': bias, 'x_state': x}

def neuron_tick_expected_rows(act: str, x_set: bool, clamp_hard: bool):
    state = {'theta': np.array([neuron_tick_f32(0.25), neuron_tick_f32(-0.4)], dtype=np.float32), 'bias': neuron_tick_f32(0.1), 'x': neuron_tick_f32(0.3)}
    inputs = [([neuron_tick_f32(0.7), neuron_tick_f32(-0.2)], [neuron_tick_f32(0.15), neuron_tick_f32(-0.05)]), ([neuron_tick_f32(-0.4), neuron_tick_f32(0.9)], [neuron_tick_f32(-0.1), neuron_tick_f32(0.05)])]
    return [neuron_tick_step(state, x_vec, back_in, act=act, x_set=x_set, clamp_hard=clamp_hard) for x_vec, back_in in inputs]

def neuron_tick_main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', default='runs/neuron_tick_trace.csv')
    parser.add_argument('--tol', type=float, default=5e-06)
    parser.add_argument('--act', choices=ACT_CHOICES, default='linear')
    parser.add_argument('--x-set', action='store_true')
    parser.add_argument('--clamp-hard', action='store_true')
    args = parser.parse_args()
    rows = read_csv_rows(args.csv)
    exp = neuron_tick_expected_rows(args.act, args.x_set, args.clamp_hard)
    fields = ['mu', 'eps', 'backsum', 'back0', 'back1', 'theta0', 'theta1', 'bias', 'x_state']
    compare_fields(rows, exp, fields, args.tol)
    print('PASS neuron tick RTL matches Python oracle')

# Neuron Contract
# Source: 02_scripts/check_neuron_contract_trace.py
# Check parameterized neuron contract traces against a Python oracle.
def neuron_contract_f32(x: float) -> np.float32:
    return f32(x)

def neuron_contract_theta_value(j: int) -> np.float32:
    return neuron_contract_f32(0.001 * float(j % 17 - 8))

def neuron_contract_x_value(j: int) -> np.float32:
    return neuron_contract_f32(0.01 * float(j % 23 - 11))

def neuron_contract_back_value(j: int) -> np.float32:
    return neuron_contract_f32(0.002 * float(j % 19 - 9))

def neuron_contract_phi_pair(x: np.ndarray, act: str) -> tuple[np.ndarray, np.ndarray]:
    return phi_pair(x, act)

def neuron_contract_step(state: dict[str, np.ndarray | np.float32], x_vec: np.ndarray, back_in: np.ndarray, act: str, x_set: bool, clamp_hard: bool) -> dict[str, np.float32]:
    theta = np.asarray(state['theta'], dtype=np.float32).copy()
    bias = neuron_contract_f32(float(state['bias']))
    x = neuron_contract_f32(float(state['x']))
    alpha = neuron_contract_f32(0.05)
    gamma = neuron_contract_f32(0.1)
    x_obs = neuron_contract_f32(0.6)
    phi_xup, _ = neuron_contract_phi_pair(x_vec, act)
    x_eff = x_obs if x_set else x
    mu = neuron_contract_f32(0.0)
    for t, xu in zip(theta, phi_xup):
        mu = neuron_contract_f32(mu + neuron_contract_f32(t * xu))
    mu = neuron_contract_f32(mu + bias)
    eps = neuron_contract_f32(x_eff - mu)
    backsum = neuron_contract_f32(0.0)
    for b in back_in:
        backsum = neuron_contract_f32(backsum + neuron_contract_f32(b))
    _, phi_prime = neuron_contract_phi_pair(np.asarray([x_eff], dtype=np.float32), act)
    back_eff = neuron_contract_f32(phi_prime[0] * backsum)
    back_vec = np.asarray([neuron_contract_f32(t * eps) for t in theta], dtype=np.float32)
    for j in range(len(theta)):
        theta[j] = neuron_contract_f32(theta[j] + neuron_contract_f32(neuron_contract_f32(alpha * eps) * phi_xup[j]))
    bias = neuron_contract_f32(bias + neuron_contract_f32(alpha * eps))
    x = x_obs if clamp_hard and x_set else neuron_contract_f32(x + neuron_contract_f32(gamma * neuron_contract_f32(back_eff - eps)))
    state['theta'] = theta
    state['bias'] = bias
    state['x'] = x
    return {'mu': mu, 'eps': eps, 'backsum': backsum, 'back0': back_vec[0], 'back_last': back_vec[-1], 'theta0': theta[0], 'theta_last': theta[-1], 'bias': bias, 'x_state': x, 'x_i': x_eff}

def neuron_contract_expected_rows(n: int, m: int, act: str, x_set: bool, clamp_hard: bool) -> list[dict[str, np.float32]]:
    state: dict[str, np.ndarray | np.float32] = {'theta': np.asarray([neuron_contract_theta_value(j) for j in range(n)], dtype=np.float32), 'bias': neuron_contract_f32(0.1), 'x': neuron_contract_f32(0.3)}
    rows = []
    x_vec = np.asarray([neuron_contract_x_value(j) for j in range(n)], dtype=np.float32)
    back_in = np.asarray([neuron_contract_back_value(j) for j in range(m)], dtype=np.float32)
    rows.append(neuron_contract_step(state, x_vec, back_in, act, x_set, clamp_hard))
    rows.append(neuron_contract_step(state, neuron_contract_f32(-0.5) * x_vec, neuron_contract_f32(-0.25) * back_in, act, x_set, clamp_hard))
    return rows

def neuron_contract_main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', required=True)
    parser.add_argument('--n', type=int, required=True)
    parser.add_argument('--m', type=int, required=True)
    parser.add_argument('--act', choices=ACT_CHOICES, default='linear')
    parser.add_argument('--x-set', action='store_true')
    parser.add_argument('--clamp-hard', action='store_true')
    parser.add_argument('--tol', type=float, default=1e-05)
    args = parser.parse_args()
    got_rows = read_csv_rows(args.csv)
    want_rows = neuron_contract_expected_rows(args.n, args.m, args.act, args.x_set, args.clamp_hard)
    fields = ['mu', 'eps', 'backsum', 'back0', 'back_last', 'theta0', 'theta_last', 'bias', 'x_state']
    compare_fields(got_rows, want_rows, fields, args.tol)
    print('PASS neuron contract RTL matches Python oracle')

# Layer Contract
# Source: 02_scripts/check_layer_contract_trace.py
# Check pc_layer tile contract traces against a Python oracle.
def layer_contract_f32(x: float) -> np.float32:
    return f32(x)

def layer_contract_x_value(j: int) -> np.float32:
    return layer_contract_f32(0.01 * float(j % 23 - 11))

def layer_contract_back_value(r: int, i: int) -> np.float32:
    return layer_contract_f32(0.002 * float((r * 7 + i * 3) % 19 - 9))

def layer_contract_phi_pair(x: np.ndarray, act: str) -> tuple[np.ndarray, np.ndarray]:
    return phi_pair(x, act)

def layer_contract_step(state: dict[str, np.ndarray], x_up: np.ndarray, back_down: np.ndarray, act: str) -> dict[str, float]:
    w = state['w'].copy()
    bias = state['bias'].copy()
    x = state['x'].copy()
    alpha = layer_contract_f32(0.05)
    gamma = layer_contract_f32(0.1)
    phi_xup, _ = layer_contract_phi_pair(x_up, act)
    mu = np.zeros(w.shape[0], dtype=np.float32)
    for i in range(w.shape[0]):
        acc = layer_contract_f32(0.0)
        for j in range(w.shape[1]):
            acc = layer_contract_f32(acc + layer_contract_f32(w[i, j] * phi_xup[j]))
        mu[i] = layer_contract_f32(acc + bias[i])
    eps = (x - mu).astype(np.float32)
    _, phi_prime = layer_contract_phi_pair(x, act)
    back_eff = np.zeros(w.shape[0], dtype=np.float32)
    for i in range(w.shape[0]):
        acc = layer_contract_f32(0.0)
        for r in range(back_down.shape[0]):
            acc = layer_contract_f32(acc + back_down[r, i])
        back_eff[i] = layer_contract_f32(phi_prime[i] * acc)
    back_kn = (w * eps[:, np.newaxis]).astype(np.float32)
    for i in range(w.shape[0]):
        mi = layer_contract_f32(alpha * eps[i])
        for j in range(w.shape[1]):
            w[i, j] = layer_contract_f32(w[i, j] + layer_contract_f32(mi * phi_xup[j]))
        bias[i] = layer_contract_f32(bias[i] + mi)
        x[i] = layer_contract_f32(x[i] + layer_contract_f32(gamma * layer_contract_f32(back_eff[i] - eps[i])))
    state['w'] = w
    state['bias'] = bias
    state['x'] = x
    return layer_contract_snapshot(state, back_kn)

def layer_contract_snapshot(state: dict[str, np.ndarray], back_kn: np.ndarray) -> dict[str, float]:
    k = state['w'].shape[0]
    n = state['w'].shape[1]
    return {'x0': float(state['x'][0]), 'x_last': float(state['x'][k - 1]), 'back00': float(back_kn[0, 0]), 'back0_last': float(back_kn[0, n - 1]), 'backlast0': float(back_kn[k - 1, 0]), 'backlast_last': float(back_kn[k - 1, n - 1]), 'backnk00': float(back_kn.T[0, 0]), 'backnk_last_last': float(back_kn.T[n - 1, k - 1]), 'theta00': float(state['w'][0, 0]), 'theta_last': float(state['w'][k - 1, n - 1]), 'bias0': float(state['bias'][0]), 'bias_last': float(state['bias'][k - 1])}

def layer_contract_expected_rows(k: int, n: int, m: int, act: str) -> list[dict[str, float]]:
    state = {'w': np.zeros((k, n), dtype=np.float32), 'bias': np.zeros(k, dtype=np.float32), 'x': np.zeros(k, dtype=np.float32)}
    x_up = np.asarray([layer_contract_x_value(j) for j in range(n)], dtype=np.float32)
    back_down = np.asarray([[layer_contract_back_value(r, i) for i in range(k)] for r in range(m)], dtype=np.float32)
    rows = [layer_contract_step(state, x_up, back_down, act)]
    rows.append(layer_contract_step(state, layer_contract_f32(-0.5) * x_up, layer_contract_f32(-0.25) * back_down, act))
    return rows

def layer_contract_main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', required=True)
    parser.add_argument('--k', type=int, required=True)
    parser.add_argument('--n', type=int, required=True)
    parser.add_argument('--m', type=int, required=True)
    parser.add_argument('--act', choices=ACT_CHOICES, default='linear')
    parser.add_argument('--tol', type=float, default=1e-05)
    args = parser.parse_args()
    got_rows = read_csv_rows(args.csv)
    want_rows = layer_contract_expected_rows(args.k, args.n, args.m, args.act)
    fields = ['x0', 'x_last', 'back00', 'back0_last', 'backlast0', 'backlast_last', 'backnk00', 'backnk_last_last', 'theta00', 'theta_last', 'bias0', 'bias_last']
    compare_fields(got_rows, want_rows, fields, args.tol)
    print('PASS layer tile RTL matches Python oracle')

# Network Tick
# Source: 02_scripts/check_network_tick_trace.py
# Compare tb_network_tick_trace RTL output against PCNetNLayer.
network_tick_FIELDS = ['x0_0', 'x0_1', 'x0_2', 'x1_0', 'x1_1', 'x1_2', 'x1_3', 'x2_0', 'x2_1', 'l0_w00', 'l0_w01', 'l0_b0', 'l1_w00', 'l1_w01', 'l1_b0', 'l0_back_0_0']

def network_tick_make_net(act_lut: list[str], alpha: float, gamma: float) -> PCNetNLayer:
    return PCNetNLayer(k_lut=[3, 4, 2], act_lut=act_lut, gamma=gamma, alpha=alpha, seed=0, rtl_init=True, gen_k_lut=[8, 64, 64], bias_init_scale=0.0, top_rtl_width=True)

def network_tick_snapshot(net: PCNetNLayer, tick: int) -> dict[str, float]:
    l0, l1, l2 = net.layers
    return {'tick': float(tick), 'x0_0': float(l0.x_state[0]), 'x0_1': float(l0.x_state[1]), 'x0_2': float(l0.x_state[2]), 'x1_0': float(l1.x_state[0]), 'x1_1': float(l1.x_state[1]), 'x1_2': float(l1.x_state[2]), 'x1_3': float(l1.x_state[3]), 'x2_0': float(l2.x_state[0]), 'x2_1': float(l2.x_state[1]), 'l0_w00': float(l0.W[0, 0]), 'l0_w01': float(l0.W[0, 1]), 'l0_b0': float(l0.bias[0]), 'l1_w00': float(l1.W[0, 0]), 'l1_w01': float(l1.W[0, 1]), 'l1_b0': float(l1.bias[0]), 'l0_back_0_0': float(l0.back_nk[0, 0])}

def network_tick_expected_rows(act_lut: list[str], alpha: float, gamma: float) -> list[dict[str, float]]:
    net = network_tick_make_net(act_lut, alpha, gamma)
    sequence = [(np.array([0.7, -0.2]), np.array([0.1, -0.3, 0.2]), True, alpha), (np.array([0.7, -0.2]), np.array([0.1, -0.3, 0.2]), True, alpha), (np.array([-0.4, 0.9]), np.array([-0.2, 0.05, 0.3]), True, alpha), (np.array([-0.4, 0.9]), np.array([-0.2, 0.05, 0.3]), False, 0.0)]
    rows = []
    for tick, (x_top, y_bottom, clamp_bottom, alpha) in enumerate(sequence, start=1):
        net.set_rates(alpha=alpha, gamma=gamma)
        net.tick_parallel(x_top, y_bottom, clamp_top=True, clamp_bottom=clamp_bottom)
        rows.append(network_tick_snapshot(net, tick))
    return rows

def network_tick_main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', default='runs/network_tick_trace.csv')
    parser.add_argument('--tol', type=float, default=5e-06)
    parser.add_argument('--act-lut', nargs=3, default=['linear', 'relu', 'linear'], choices=ACT_CHOICES)
    parser.add_argument('--alpha', type=float, default=0.05)
    parser.add_argument('--gamma', type=float, default=0.1)
    args = parser.parse_args()
    got_rows = read_csv_rows(args.csv)
    want_rows = network_tick_expected_rows(args.act_lut, args.alpha, args.gamma)
    compare_fields(got_rows, want_rows, network_tick_FIELDS, args.tol)
    print('PASS network tick RTL matches PCNetNLayer')


# Online Engine
# Compare hardware-shaped online operation traces against OnlinePCEngine.
online_engine_FIELDS = [
    'global_tick', 'op_tick', 'alpha', 'gamma', 'clamp_top', 'clamp_bottom',
    'top_0', 'top_1', 'bottom_0', 'bottom_1',
    'out_0', 'out_1',
    'l1_x_0', 'l1_x_1', 'l1_x_2',
    'l2_x_0', 'l2_x_1',
    'l0_eps_0', 'l1_eps_0',
    'l0_w_0_0', 'l0_w_0_1', 'l0_b_0',
    'l1_w_0_0', 'l1_w_0_1', 'l1_b_0',
]

def online_engine_expected_rows() -> list[dict[str, object]]:
    engine = OnlinePCEngine(
        k_lut=[2, 3, 2],
        act_lut=['linear', 'relu', 'linear'],
        gen_k_lut=[8, 256, 256],
    )
    full_rows = engine.run_ops(deterministic_ops('alternating'))
    rows = []
    for row in full_rows:
        rows.append({
            'global_tick': row['global_tick'],
            'op': row['op'],
            'op_tick': row['op_tick'],
            'alpha': row['alpha'],
            'gamma': row['gamma'],
            'clamp_top': row['clamp_top'],
            'clamp_bottom': row['clamp_bottom'],
            'top_0': row['top_0'],
            'top_1': row['top_1'],
            'bottom_0': row['bottom_0'],
            'bottom_1': row['bottom_1'],
            'out_0': row['out_0'],
            'out_1': row['out_1'],
            'l1_x_0': row['l1_x_0'],
            'l1_x_1': row['l1_x_1'],
            'l1_x_2': row['l1_x_2'],
            'l2_x_0': row['l2_x_0'],
            'l2_x_1': row['l2_x_1'],
            'l0_eps_0': row['l0_eps_0'],
            'l1_eps_0': row['l1_eps_0'],
            'l0_w_0_0': row['l0_w_0_0'],
            'l0_w_0_1': row['l0_w_0_1'],
            'l0_b_0': row['l0_b_0'],
            'l1_w_0_0': row['l1_w_0_0'],
            'l1_w_0_1': row['l1_w_0_1'],
            'l1_b_0': row['l1_b_0'],
        })
    return rows

def compare_online_engine_rows(got_rows, want_rows, fields, tol: float) -> None:
    max_abs = 0.0
    failures = []
    if len(got_rows) != len(want_rows):
        print(f'FAIL row count got={len(got_rows)} expected={len(want_rows)}')
        raise SystemExit(1)
    for idx, (got, want) in enumerate(zip(got_rows, want_rows), start=1):
        if got['op'] != want['op']:
            failures.append((idx, 'op', got['op'], want['op'], None))
        for field in fields:
            g = float(got[field])
            w = float(want[field])
            err = abs(g - w)
            max_abs = max(max_abs, err)
            if err > tol:
                failures.append((idx, field, g, w, err))
    print(f'rows={len(got_rows)} max_abs_error={max_abs:.9g} tol={tol:g}')
    if failures:
        for idx, field, got, want, err in failures[:40]:
            if err is None:
                print(f'FAIL row={idx} field={field} got={got} expected={want}')
            else:
                print(f'FAIL row={idx} field={field} got={got:.9g} expected={want:.9g} abs={err:.9g}')
        if len(failures) > 40:
            print(f'... {len(failures) - 40} more failures')
        raise SystemExit(1)

def online_engine_main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', default='runs/online_engine_trace.csv')
    parser.add_argument('--tol', type=float, default=5e-06)
    args = parser.parse_args()
    got_rows = read_csv_rows(args.csv)
    want_rows = online_engine_expected_rows()
    compare_online_engine_rows(got_rows, want_rows, online_engine_FIELDS, args.tol)
    print('PASS online engine RTL trace matches OnlinePCEngine')


# CartPole Online Ops
# Replay a Millidge-derived online CartPole operation artifact through OnlinePCEngine.
def cartpole_online_load_artifact(path: str | Path) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    data = np.load(path, allow_pickle=False)
    meta = json.loads(str(data['meta_json']))
    arrays = {name: np.asarray(data[name], dtype=np.float64) for name in data.files if name != 'meta_json'}
    return meta, arrays


def cartpole_online_kernel_shape(prefix: str, hidden: int) -> tuple[list[int], list[str]]:
    if prefix in ('transition', 'encoder', 'decoder'):
        top_dim = 6 if prefix == 'transition' else 4
        return [4, hidden, top_dim], ['linear', 'relu', 'linear']
    if prefix in ('value', 'policy'):
        return [2, hidden, 4], ['relu', 'linear', 'linear']
    raise ValueError(f"unknown kernel prefix: {prefix}")


def cartpole_online_make_engine(meta: dict[str, object], arrays: dict[str, np.ndarray], prefix: str) -> OnlinePCEngine:
    hidden = int(meta['hidden'])
    k_lut, act_lut = cartpole_online_kernel_shape(prefix, hidden)
    engine = OnlinePCEngine(
        k_lut=k_lut,
        act_lut=act_lut,
        alpha=0.0,
        gamma=0.1,
        seed=0,
        rtl_init=True,
        gen_k_lut=[8, 64, 64],
        top_rtl_width=True,
    )
    engine.net.layers[0].W = arrays[f'{prefix}_W0'].copy()
    engine.net.layers[0].bias = arrays[f'{prefix}_b0'].copy()
    engine.net.layers[1].W = arrays[f'{prefix}_W1'].copy()
    engine.net.layers[1].bias = arrays[f'{prefix}_b1'].copy()
    return engine


def cartpole_online_replay(meta: dict[str, object], arrays: dict[str, np.ndarray], tol: float) -> None:
    if meta.get('format') != 'cartpole_online_ops_v1':
        raise SystemExit(f"unsupported artifact format: {meta.get('format')}")
    engines = {
        'value': cartpole_online_make_engine(meta, arrays, 'value'),
        'policy': cartpole_online_make_engine(meta, arrays, 'policy'),
    }
    if bool(meta.get('has_transition', False)):
        engines['transition'] = cartpole_online_make_engine(meta, arrays, 'transition')
    if bool(meta.get('has_encoder', False)):
        engines['encoder'] = cartpole_online_make_engine(meta, arrays, 'encoder')
    if bool(meta.get('has_decoder', False)):
        engines['decoder'] = cartpole_online_make_engine(meta, arrays, 'decoder')
    value_scale = float(meta['value_scale'])
    failures = []
    max_abs = 0.0
    ops = list(meta['ops'])
    for op in ops:
        kernel = str(op['kernel'])
        engine = engines[kernel]
        bottom = op['bottom']
        rows = engine.run_op(OnlinePCOp(
            name=str(op['name']),
            ticks=int(op['ticks']),
            alpha=float(op['alpha']),
            gamma=float(op['gamma']),
            top=np.asarray(op['top'], dtype=np.float64),
            bottom=None if bottom is None else np.asarray(bottom, dtype=np.float64),
            clamp_top=bool(op['clamp_top']),
            clamp_bottom=bool(op['clamp_bottom']),
            reset_state=bool(op['reset_state']),
        ))
        got = np.asarray(engine.read_bottom(), dtype=np.float64)
        if kernel == 'value':
            got = got * value_scale
        want = np.asarray(op['output'], dtype=np.float64)
        diff = np.abs(got - want)
        err = float(np.max(diff)) if diff.size else 0.0
        max_abs = max(max_abs, err)
        if err > tol:
            failures.append((int(op['op_index']), kernel, str(op['name']), got, want, err))
    print(f"ops={len(ops)} max_abs_error={max_abs:.9g} tol={tol:g}")
    if failures:
        for op_index, kernel, name, got, want, err in failures[:20]:
            print(f"FAIL op={op_index} kernel={kernel} name={name} got={got} expected={want} abs={err:.9g}")
        if len(failures) > 20:
            print(f"... {len(failures) - 20} more failures")
        raise SystemExit(1)


def cartpole_online_ops_main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--artifact', required=True)
    parser.add_argument('--tol', type=float, default=5e-09)
    args = parser.parse_args()
    meta, arrays = cartpole_online_load_artifact(args.artifact)
    cartpole_online_replay(meta, arrays, args.tol)
    print('PASS CartPole online op artifact replays through OnlinePCEngine')


def cartpole_aif_terms_main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--artifact', required=True)
    parser.add_argument('--tol', type=float, default=1e-09)
    args = parser.parse_args()
    meta, _ = cartpole_online_load_artifact(args.artifact)
    terms = list(meta.get('aif_terms', []))
    mode = str(meta.get('aif_target_mode', 'legacy'))
    discount = float(meta.get('discount', 0.99))
    epistemic_scale = float(meta.get('aif_epistemic_scale', 0.01))
    ambiguity_scale = float(meta.get('aif_ambiguity_scale', 0.0))
    failures = []
    max_abs = 0.0
    for row in terms:
        reward_term = float(row['reward_term'])
        transition_error = float(row['transition_error'])
        decoder_recon_error = float(row['decoder_recon_error'])
        bootstrapped_efe = float(row['bootstrapped_efe'])
        got_epistemic = float(row['epistemic_term'])
        got_ambiguity = float(row['ambiguity_term'])
        got_target = float(row['efe_target'])
        want_epistemic = epistemic_scale * transition_error
        want_ambiguity = ambiguity_scale * decoder_recon_error
        if mode == 'legacy':
            want_target = reward_term + want_epistemic + discount * bootstrapped_efe
        elif mode == 'algorithm1':
            want_target = reward_term + want_epistemic - want_ambiguity + discount * bootstrapped_efe
        else:
            failures.append((row.get('episode'), row.get('step'), f'unknown mode {mode}', 0.0))
            continue
        err = max(
            abs(got_epistemic - want_epistemic),
            abs(got_ambiguity - want_ambiguity),
            abs(got_target - want_target),
        )
        max_abs = max(max_abs, err)
        if err > args.tol:
            failures.append((row.get('episode'), row.get('step'), 'term mismatch', err))
    print(f"aif_terms={len(terms)} mode={mode} max_abs_error={max_abs:.9g} tol={args.tol:g}")
    if failures:
        for episode, step, reason, err in failures[:20]:
            print(f"FAIL episode={episode} step={step} {reason} abs={err:.9g}")
        if len(failures) > 20:
            print(f"... {len(failures) - 20} more failures")
        raise SystemExit(1)
    print('PASS CartPole AIF scalar terms match artifact formula')


def cartpole_machine_trace_main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--artifact', required=True)
    parser.add_argument('--json', default=None, help='optional sidecar machine trace JSON to compare with artifact payload')
    parser.add_argument('--min-changed-kernels', type=int, default=5)
    args = parser.parse_args()
    meta, _ = cartpole_online_load_artifact(args.artifact)
    trace = meta.get('machine_trace')
    if not isinstance(trace, dict):
        print('FAIL artifact is missing machine_trace')
        raise SystemExit(1)
    if args.json:
        with open(args.json, encoding='utf-8') as f:
            sidecar = json.load(f)
        if sidecar != trace:
            print('FAIL sidecar machine trace JSON does not match artifact machine_trace payload')
            raise SystemExit(1)

    failures: list[str] = []
    if trace.get('format') != 'cartpole_machine_trace_v1':
        failures.append(f"format={trace.get('format')!r}")
    steps = trace.get('steps')
    if not isinstance(steps, list) or not steps:
        failures.append('steps missing or empty')
        steps = []
    terms_by_key = {
        (int(term['episode']), int(term['step'])): term
        for term in meta.get('aif_terms', [])
    }
    if len(steps) != len(terms_by_key):
        failures.append(f"step count {len(steps)} != aif_terms {len(terms_by_key)}")

    required_kernels = {'encoder', 'decoder', 'transition', 'value', 'policy'}
    required_step_fields = {
        'episode', 'step', 'reset_before_step', 'observation', 'next_observation',
        'reward', 'action', 'done', 'scalar_terms', 'kernel_outputs',
        'reset_markers', 'learned_weight_checksums',
    }
    required_scalar_fields = {
        'reward_term', 'epistemic_term', 'ambiguity_term', 'bootstrapped_efe',
        'efe_target', 'transition_error', 'decoder_recon_error',
    }
    required_kernel_outputs = {
        'encoder': {'cartpole_encoder_query_current', 'cartpole_encoder_query_next'},
        'decoder': {'cartpole_decoder_query_current', 'cartpole_decoder_query_next'},
        'transition': {'cartpole_transition_query'},
        'value': {'cartpole_value_query_current', 'cartpole_value_query_next', 'cartpole_value_query_after_value_learn'},
        'policy': {'cartpole_policy_query', 'cartpole_policy_query_next', 'cartpole_policy_query_before_learn'},
    }

    changed_kernels: set[str] = set()
    initial = trace.get('initial_weight_checksums', {})
    final = trace.get('final_weight_checksums', {})
    if not isinstance(initial, dict) or not isinstance(final, dict):
        failures.append('initial/final weight checksums missing')
        initial = {}
        final = {}
    for kernel in required_kernels:
        init_combined = initial.get(kernel, {}).get('combined') if isinstance(initial.get(kernel), dict) else None
        final_combined = final.get(kernel, {}).get('combined') if isinstance(final.get(kernel), dict) else None
        if not init_combined:
            failures.append(f'{kernel} initial checksum missing')
        if not final_combined:
            failures.append(f'{kernel} final checksum missing')
        if init_combined and final_combined and init_combined != final_combined:
            changed_kernels.add(kernel)

    done_count = 0
    reset_before_count = 0
    for idx, step in enumerate(steps):
        if not isinstance(step, dict):
            failures.append(f'step[{idx}] is not an object')
            continue
        missing = required_step_fields - set(step)
        if missing:
            failures.append(f"step[{idx}] missing fields {sorted(missing)}")
            continue
        key = (int(step['episode']), int(step['step']))
        term = terms_by_key.get(key)
        if term is None:
            failures.append(f'step[{idx}] has no matching aif_terms row for {key}')
            continue
        if bool(step['done']):
            done_count += 1
        if bool(step['reset_before_step']):
            reset_before_count += 1
        if len(step['observation']) != int(trace.get('state_size', 4)):
            failures.append(f'step[{idx}] observation width mismatch')
        if len(step['next_observation']) != int(trace.get('state_size', 4)):
            failures.append(f'step[{idx}] next_observation width mismatch')
        scalar_terms = step['scalar_terms']
        if not isinstance(scalar_terms, dict):
            failures.append(f'step[{idx}] scalar_terms is not an object')
        else:
            missing_scalar = required_scalar_fields - set(scalar_terms)
            if missing_scalar:
                failures.append(f"step[{idx}] scalar_terms missing {sorted(missing_scalar)}")
            for field in required_scalar_fields & set(scalar_terms):
                err = abs(float(scalar_terms[field]) - float(term[field]))
                if err > 1e-12:
                    failures.append(f'step[{idx}] scalar {field} mismatch abs={err:g}')
        outputs = step['kernel_outputs']
        if not isinstance(outputs, dict):
            failures.append(f'step[{idx}] kernel_outputs is not an object')
        else:
            for kernel, names in required_kernel_outputs.items():
                got = outputs.get(kernel, {})
                if not isinstance(got, dict):
                    failures.append(f'step[{idx}] kernel_outputs.{kernel} missing')
                    continue
                missing_names = names - set(got)
                if missing_names:
                    failures.append(f"step[{idx}] {kernel} outputs missing {sorted(missing_names)}")
        reset_markers = step['reset_markers']
        if not isinstance(reset_markers, dict):
            failures.append(f'step[{idx}] reset_markers is not an object')
        else:
            for kernel in required_kernels:
                if kernel not in reset_markers:
                    failures.append(f'step[{idx}] reset marker missing {kernel}')
        checksums = step['learned_weight_checksums']
        if not isinstance(checksums, dict):
            failures.append(f'step[{idx}] learned_weight_checksums is not an object')
        else:
            for kernel in required_kernels:
                combined = checksums.get(kernel, {}).get('combined') if isinstance(checksums.get(kernel), dict) else None
                if not combined:
                    failures.append(f'step[{idx}] checksum missing {kernel}')

    if len(changed_kernels) < args.min_changed_kernels:
        failures.append(
            f"only {len(changed_kernels)} kernels changed checksum; expected at least {args.min_changed_kernels}"
        )
    print(
        f"machine_trace_steps={len(steps)} done_steps={done_count} reset_before_steps={reset_before_count} "
        f"changed_kernels={','.join(sorted(changed_kernels))}"
    )
    if failures:
        for failure in failures[:30]:
            print(f'FAIL {failure}')
        if len(failures) > 30:
            print(f"... {len(failures) - 30} more failures")
        raise SystemExit(1)
    print('PASS CartPole machine trace format is complete and internally consistent')


def cartpole_aif_scalar_rtl_main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--artifact', required=True)
    parser.add_argument('--csv', required=True)
    parser.add_argument('--tol', type=float, default=2e-05)
    args = parser.parse_args()
    meta, _ = cartpole_online_load_artifact(args.artifact)
    terms = list(meta.get('aif_terms', []))
    rows = read_csv_rows(args.csv)
    failures = []
    max_abs = 0.0
    if len(rows) != len(terms):
        print(f"FAIL row count got={len(rows)} expected={len(terms)}")
        raise SystemExit(1)
    for row in rows:
        idx = int(row['idx'])
        if idx < 0 or idx >= len(terms):
            failures.append((idx, 'idx_out_of_range', 0.0))
            continue
        term = terms[idx]
        expected = {
            'transition_error': float(term['transition_error']),
            'decoder_recon_error': float(term['decoder_recon_error']),
            'bootstrapped_efe': float(term['bootstrapped_efe']),
            'epistemic_term': float(term['epistemic_term']),
            'ambiguity_term': float(term['ambiguity_term']),
            'efe_target': float(term['efe_target']),
        }
        for key, want in expected.items():
            got = float(row[key])
            err = abs(got - want)
            max_abs = max(max_abs, err)
            if err > args.tol:
                failures.append((idx, key, err))
    print(f"aif_scalar_rows={len(rows)} max_abs_error={max_abs:.9g} tol={args.tol:g}")
    if failures:
        for idx, key, err in failures[:20]:
            print(f"FAIL idx={idx} field={key} abs={err:.9g}")
        if len(failures) > 20:
            print(f"... {len(failures) - 20} more failures")
        raise SystemExit(1)
    print('PASS AIF scalar RTL terms match artifact')


def cartpole_online_value_rtl_main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--artifact', required=True)
    parser.add_argument('--csv', required=True)
    parser.add_argument('--tol', type=float, default=5e-04)
    args = parser.parse_args()
    meta, _ = cartpole_online_load_artifact(args.artifact)
    value_ops = {int(op['op_index']): op for op in meta['ops'] if op['kernel'] == 'value'}
    rows = read_csv_rows(args.csv)
    failures = []
    max_abs = 0.0
    if len(rows) != len(value_ops):
        print(f"FAIL row count got={len(rows)} expected={len(value_ops)}")
        raise SystemExit(1)
    for row in rows:
        op_index = int(row['op_index'])
        op = value_ops.get(op_index)
        if op is None:
            failures.append((op_index, 'missing_op', None, None, None))
            continue
        got = np.asarray([float(row['out_0']), float(row['out_1'])], dtype=np.float64)
        want = np.asarray(op['output'], dtype=np.float64)
        diff = np.abs(got - want)
        err = float(np.max(diff))
        max_abs = max(max_abs, err)
        if err > args.tol:
            failures.append((op_index, str(op['name']), got, want, err))
    print(f"rows={len(rows)} max_abs_error={max_abs:.9g} tol={args.tol:g}")
    if failures:
        for op_index, name, got, want, err in failures[:20]:
            if err is None:
                print(f"FAIL op={op_index} {name}")
            else:
                print(f"FAIL op={op_index} name={name} got={got} expected={want} abs={err:.9g}")
        if len(failures) > 20:
            print(f"... {len(failures) - 20} more failures")
        raise SystemExit(1)
    print('PASS CartPole online value RTL replay matches artifact')


def cartpole_online_top_rtl_main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--artifact', required=True)
    parser.add_argument('--csv', required=True)
    parser.add_argument('--kernel', choices=['value', 'policy', 'transition', 'encoder', 'decoder'], required=True)
    parser.add_argument('--tol', type=float, default=5e-04)
    args = parser.parse_args()
    meta, _ = cartpole_online_load_artifact(args.artifact)
    ops = {int(op['op_index']): op for op in meta['ops'] if op['kernel'] == args.kernel}
    rows = read_csv_rows(args.csv)
    failures = []
    max_abs = 0.0
    if len(rows) != len(ops):
        print(f"FAIL row count got={len(rows)} expected={len(ops)}")
        raise SystemExit(1)
    value_scale = float(meta.get('value_scale', 1.0))
    for row in rows:
        op_index = int(row['op_index'])
        op = ops.get(op_index)
        if op is None:
            failures.append((op_index, 'missing_op', None, None, None))
            continue
        want = np.asarray(op['output'], dtype=np.float64)
        got = np.asarray([float(row[f'out_{i}']) for i in range(want.shape[0])], dtype=np.float64)
        if args.kernel == 'value':
            got = got * value_scale
        diff = np.abs(got - want)
        err = float(np.max(diff)) if diff.size else 0.0
        max_abs = max(max_abs, err)
        if err > args.tol:
            failures.append((op_index, str(op['name']), got, want, err))
    print(f"kernel={args.kernel} rows={len(rows)} max_abs_error={max_abs:.9g} tol={args.tol:g}")
    if failures:
        for op_index, name, got, want, err in failures[:20]:
            if err is None:
                print(f"FAIL op={op_index} {name}")
            else:
                print(f"FAIL op={op_index} name={name} got={got} expected={want} abs={err:.9g}")
        if len(failures) > 20:
            print(f"... {len(failures) - 20} more failures")
        raise SystemExit(1)
    print(f'PASS online engine top RTL {args.kernel} ops match op artifact')


def cartpole_online_mixed_top_rtl_main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--artifact', required=True)
    parser.add_argument('--csv', required=True)
    parser.add_argument('--tol', type=float, default=2e-03)
    args = parser.parse_args()
    meta, _ = cartpole_online_load_artifact(args.artifact)
    ops = {int(op['op_index']): op for op in meta['ops']}
    kernel_ids = {
        'encoder': 0,
        'decoder': 1,
        'value': 2,
        'policy': 3,
        'transition': 4,
    }
    rows = read_csv_rows(args.csv)
    failures = []
    max_abs = 0.0
    by_kernel: dict[str, list[float]] = {}
    if len(rows) != len(ops):
        print(f"FAIL row count got={len(rows)} expected={len(ops)}")
        raise SystemExit(1)
    value_scale = float(meta.get('value_scale', 1.0))
    for row in rows:
        op_index = int(row['op_index'])
        op = ops.get(op_index)
        if op is None:
            failures.append((op_index, 'missing_op', None, None, None))
            continue
        kernel = str(op['kernel'])
        got_kernel_id = int(row['kernel_id'])
        want_kernel_id = kernel_ids[kernel]
        if got_kernel_id != want_kernel_id:
            failures.append((op_index, f'kernel_id got={got_kernel_id} expected={want_kernel_id}', None, None, None))
            continue
        want = np.asarray(op['output'], dtype=np.float64)
        got = np.asarray([float(row[f'out_{i}']) for i in range(want.shape[0])], dtype=np.float64)
        if kernel == 'value':
            got = got * value_scale
        diff = np.abs(got - want)
        err = float(np.max(diff)) if diff.size else 0.0
        max_abs = max(max_abs, err)
        by_kernel.setdefault(kernel, []).append(err)
        if err > args.tol:
            failures.append((op_index, f"{kernel}:{op['name']}", got, want, err))
    print(f"rows={len(rows)} max_abs_error={max_abs:.9g} tol={args.tol:g}")
    for kernel in ('encoder', 'decoder', 'value', 'policy', 'transition'):
        errs = by_kernel.get(kernel, [])
        if errs:
            print(f"kernel={kernel} rows={len(errs)} max_abs_error={max(errs):.9g}")
    if failures:
        for op_index, name, got, want, err in failures[:20]:
            if err is None:
                print(f"FAIL op={op_index} {name}")
            else:
                print(f"FAIL op={op_index} name={name} got={got} expected={want} abs={err:.9g}")
        if len(failures) > 20:
            print(f"... {len(failures) - 20} more failures")
        raise SystemExit(1)
    print('PASS mixed online engine top RTL ops match op artifact')


def cartpole_online_env_loop_rtl_main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--artifact', required=True)
    parser.add_argument('--csv', required=True)
    parser.add_argument('--tol', type=float, default=2e-03)
    args = parser.parse_args()
    meta, _ = cartpole_online_load_artifact(args.artifact)
    ops = {int(op['op_index']): op for op in meta['ops']}
    ops_by_key = {
        (int(op['episode']), int(op['step']), str(op['name'])): op
        for op in meta['ops']
    }
    terms_by_step = {
        (int(term['episode']), int(term['step'])): term
        for term in meta.get('aif_terms', [])
    }
    kernel_ids = {
        'encoder': 0,
        'decoder': 1,
        'value': 2,
        'policy': 3,
        'transition': 4,
    }
    rows = read_csv_rows(args.csv)
    failures = []
    max_abs = 0.0
    max_target_abs = 0.0
    by_kernel: dict[str, list[float]] = {}
    value_rows = 0
    if len(rows) != len(ops):
        print(f"FAIL row count got={len(rows)} expected={len(ops)}")
        raise SystemExit(1)

    def argmax_probs(logits: np.ndarray) -> np.ndarray:
        probs = np.zeros_like(logits, dtype=np.float64)
        probs[int(np.argmax(logits))] = 1.0
        return probs

    target_by_op_index: dict[int, float] = {}
    discount = float(meta.get('discount', 0.99))
    for (episode, step), term in terms_by_step.items():
        policy_next = ops_by_key[(episode, step, 'cartpole_policy_query_next')]
        value_next = ops_by_key[(episode, step, 'cartpole_value_query_next')]
        probs = argmax_probs(np.asarray(policy_next['output'], dtype=np.float64))
        next_g = np.asarray(value_next['output'], dtype=np.float64)
        bootstrap = 0.0 if bool(term.get('done', False)) else float(np.dot(probs, next_g))
        target = (
            float(term['reward_term'])
            + float(term['epistemic_term'])
            - float(term['ambiguity_term'])
            + discount * bootstrap
        )
        for name in ('cartpole_value_infer', 'cartpole_value_learn'):
            target_by_op_index[int(ops_by_key[(episode, step, name)]['op_index'])] = target

    for row in rows:
        op_index = int(row['op_index'])
        op = ops.get(op_index)
        if op is None:
            failures.append((op_index, 'missing_op', None, None, None))
            continue
        kernel = str(op['kernel'])
        got_kernel_id = int(row['kernel_id'])
        want_kernel_id = kernel_ids[kernel]
        if got_kernel_id != want_kernel_id:
            failures.append((op_index, f'kernel_id got={got_kernel_id} expected={want_kernel_id}', None, None, None))
            continue

        if op_index in target_by_op_index:
            got_target = float(row['scalar_efe_target'])
            target_err = abs(got_target - target_by_op_index[op_index])
            max_target_abs = max(max_target_abs, target_err)
            if target_err > args.tol:
                failures.append((op_index, f"scalar_target:{op['name']}", got_target, target_by_op_index[op_index], target_err))

        if kernel == 'value':
            value_rows += 1
            continue

        want = np.asarray(op['output'], dtype=np.float64)
        got = np.asarray([float(row[f'out_{i}']) for i in range(want.shape[0])], dtype=np.float64)
        diff = np.abs(got - want)
        err = float(np.max(diff)) if diff.size else 0.0
        max_abs = max(max_abs, err)
        by_kernel.setdefault(kernel, []).append(err)
        if err > args.tol:
            failures.append((op_index, f"{kernel}:{op['name']}", got, want, err))
    print(
        f"rows={len(rows)} non_value_max_abs_error={max_abs:.9g} "
        f"scalar_target_max_abs_error={max_target_abs:.9g} tol={args.tol:g}"
    )
    for kernel in ('encoder', 'decoder', 'policy', 'transition'):
        errs = by_kernel.get(kernel, [])
        if errs:
            print(f"kernel={kernel} rows={len(errs)} max_abs_error={max(errs):.9g}")
    print(f"kernel=value rows={value_rows} checked=scalar-target-only")
    if failures:
        for op_index, name, got, want, err in failures[:20]:
            if err is None:
                print(f"FAIL op={op_index} {name}")
            else:
                print(f"FAIL op={op_index} name={name} got={got} expected={want} abs={err:.9g}")
        if len(failures) > 20:
            print(f"... {len(failures) - 20} more failures")
        raise SystemExit(1)
    print('PASS environment-loop RTL owns argmax policy probabilities and matches non-value kernels')


def cartpole_online_learning_audit_rtl_main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', required=True)
    parser.add_argument('--expected', required=True)
    parser.add_argument('--audit', required=True)
    parser.add_argument('--tol', type=float, default=2e-03)
    parser.add_argument('--min-delta', type=float, default=1e-07)
    args = parser.parse_args()
    got_rows = {int(row['op_index']): row for row in read_csv_rows(args.csv)}
    expected_rows = read_csv_rows(args.expected)
    audit_rows = read_csv_rows(args.audit)
    failures = []
    max_abs = 0.0
    by_kernel: dict[str, list[float]] = {}
    probes_by_kernel: dict[str, list[float]] = {}
    if len(got_rows) != len(expected_rows):
        print(f"FAIL row count got={len(got_rows)} expected={len(expected_rows)}")
        raise SystemExit(1)

    for want in expected_rows:
        op_index = int(want['op_index'])
        got = got_rows.get(op_index)
        if got is None:
            failures.append((op_index, want['kernel'], want['name'], 'missing row', None, None))
            continue
        dims = 2 if want['kernel'] in ('value', 'policy') else 4
        got_vec = np.asarray([float(got[f'out_{i}']) for i in range(dims)], dtype=np.float64)
        want_vec = np.asarray([float(want[f'out_{i}']) for i in range(dims)], dtype=np.float64)
        diff = np.abs(got_vec - want_vec)
        err = float(np.max(diff)) if diff.size else 0.0
        max_abs = max(max_abs, err)
        by_kernel.setdefault(str(want['kernel']), []).append(err)
        if err > args.tol:
            failures.append((op_index, want['kernel'], want['name'], got_vec, want_vec, err))

    for row in audit_rows:
        kernel = str(row['kernel'])
        delta = float(row['before_after_delta'])
        probes_by_kernel.setdefault(kernel, []).append(delta)

    required = {'encoder', 'decoder', 'transition', 'policy', 'value'}
    for kernel in sorted(required):
        deltas = probes_by_kernel.get(kernel, [])
        if not deltas:
            failures.append((-1, kernel, 'missing learn audit probe', None, None, None))
            continue
        if max(deltas) <= args.min_delta:
            failures.append((-1, kernel, f'learn probes did not change behavior above {args.min_delta:g}', max(deltas), None, None))

    print(f"rows={len(expected_rows)} max_abs_error={max_abs:.9g} tol={args.tol:g}")
    for kernel in ('encoder', 'decoder', 'transition', 'policy', 'value'):
        errs = by_kernel.get(kernel, [])
        deltas = probes_by_kernel.get(kernel, [])
        if errs:
            print(
                f"kernel={kernel} rows={len(errs)} max_abs_error={max(errs):.9g} "
                f"learn_probes={len(deltas)} max_learn_delta={(max(deltas) if deltas else 0.0):.9g}"
            )
    if failures:
        for op_index, kernel, name, got, want, err in failures[:20]:
            print(f"FAIL op={op_index} kernel={kernel} name={name} got={got} expected={want} abs={err}")
        if len(failures) > 20:
            print(f"... {len(failures) - 20} more failures")
        raise SystemExit(1)
    print('PASS PC learn audit: all five kernels update behavior and RTL matches Python audit probes')

# Supervised File
# Source: 02_scripts/check_supervised_file_trace.py
# Compare file-driven supervised RTL trace against PCNetNLayer.
def supervised_file_load_dataset(path: str, k2: int, k0: int) -> tuple[np.ndarray, np.ndarray]:
    data = np.loadtxt(path, dtype=np.float64)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    expected_cols = k2 + k0
    if data.shape[1] != expected_cols:
        raise ValueError(f'{path} has {data.shape[1]} columns, expected {expected_cols}')
    return (data[:, :k2], data[:, k2:])

def supervised_file_make_net(k0: int, k1: int, k2: int, alpha: float, gamma: float) -> PCNetNLayer:
    return PCNetNLayer(k_lut=[k0, k1, k2], act_lut=['linear', 'relu', 'linear'], gamma=gamma, alpha=alpha, seed=0, rtl_init=True, gen_k_lut=[8, 64, 64], bias_init_scale=0.0, top_rtl_width=True)

def supervised_file_eval_mse(net: PCNetNLayer, x: np.ndarray, y: np.ndarray, gamma: float, eval_ticks: int) -> float:
    net.set_rates(alpha=0.0, gamma=gamma)
    acc = 0.0
    for xs, ys in zip(x, y):
        for _ in range(eval_ticks):
            net.tick_parallel(xs, None, clamp_top=True, clamp_bottom=False)
        diff = net.x0 - ys
        acc += float(np.dot(diff, diff)) / y.shape[1]
    return acc / len(x)

def supervised_file_expected_rows(args) -> list[tuple[int, float]]:
    x, y = supervised_file_load_dataset(args.data, args.k2, args.k0)
    if len(x) != args.samples:
        raise ValueError(f'{args.data} has {len(x)} rows, expected {args.samples}')
    net = supervised_file_make_net(args.k0, args.k1, args.k2, args.alpha, args.gamma)
    rows = [(0, supervised_file_eval_mse(net, x, y, args.gamma, args.eval_ticks))]
    for ep in range(args.epochs):
        for xs, ys in zip(x, y):
            net.set_rates(alpha=0.0, gamma=args.gamma)
            for _ in range(args.infer_ticks):
                net.tick_parallel(xs, ys, clamp_top=True, clamp_bottom=True)
            net.set_rates(alpha=args.alpha, gamma=args.gamma)
            for _ in range(args.learn_ticks):
                net.tick_parallel(xs, ys, clamp_top=True, clamp_bottom=True)
        rows.append((ep + 1, supervised_file_eval_mse(net, x, y, args.gamma, args.eval_ticks)))
    return rows

def supervised_file_main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', required=True)
    parser.add_argument('--data', required=True)
    add_shape_args(parser, required=True)
    parser.add_argument('--samples', type=int, required=True)
    add_learning_args(parser, epochs=2, infer_ticks=10, learn_ticks=2, eval_ticks=16, alpha=0.03, gamma=0.06, tol=5e-05)
    args = parser.parse_args()
    compare_curve(read_curve(args.csv), supervised_file_expected_rows(args), args.tol)
    print('PASS file-driven supervised RTL learning curve matches PCNetNLayer')

# Supervised Fixed
# Source: 02_scripts/check_supervised_fixed_trace.py
# Compare fixed supervised RTL learning trace against PCNetNLayer.
supervised_fixed_X = np.array([[0.7, -0.2], [-0.4, 0.9], [0.2, 0.3], [-0.8, -0.5]], dtype=np.float64)
supervised_fixed_Y = np.array([[0.1, -0.3, 0.2], [-0.2, 0.05, 0.3], [0.25, -0.1, 0.0], [-0.15, 0.2, -0.25]], dtype=np.float64)

def supervised_fixed_make_net(alpha: float, gamma: float) -> PCNetNLayer:
    return PCNetNLayer(k_lut=[3, 4, 2], act_lut=['linear', 'relu', 'linear'], gamma=gamma, alpha=alpha, seed=0, rtl_init=True, gen_k_lut=[8, 64, 64], bias_init_scale=0.0, top_rtl_width=True)

def supervised_fixed_eval_mse(net: PCNetNLayer, gamma: float, eval_ticks: int) -> float:
    net.set_rates(alpha=0.0, gamma=gamma)
    acc = 0.0
    for x, y in zip(supervised_fixed_X, supervised_fixed_Y):
        for _ in range(eval_ticks):
            net.tick_parallel(x, None, clamp_top=True, clamp_bottom=False)
        diff = net.x0 - y
        acc += float(np.dot(diff, diff)) / supervised_fixed_Y.shape[1]
    return acc / len(supervised_fixed_X)

def supervised_fixed_expected_rows(epochs: int, infer_ticks: int, learn_ticks: int, eval_ticks: int, alpha: float, gamma: float) -> list[tuple[int, float]]:
    net = supervised_fixed_make_net(alpha, gamma)
    rows = [(0, supervised_fixed_eval_mse(net, gamma, eval_ticks))]
    for ep in range(epochs):
        for x, y in zip(supervised_fixed_X, supervised_fixed_Y):
            net.set_rates(alpha=0.0, gamma=gamma)
            for _ in range(infer_ticks):
                net.tick_parallel(x, y, clamp_top=True, clamp_bottom=True)
            net.set_rates(alpha=alpha, gamma=gamma)
            for _ in range(learn_ticks):
                net.tick_parallel(x, y, clamp_top=True, clamp_bottom=True)
        rows.append((ep + 1, supervised_fixed_eval_mse(net, gamma, eval_ticks)))
    return rows

def supervised_fixed_main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', default='runs/supervised_fixed_trace.csv')
    add_learning_args(parser, epochs=3, infer_ticks=10, learn_ticks=2, eval_ticks=20, alpha=0.05, gamma=0.1, tol=5e-05)
    args = parser.parse_args()
    want = supervised_fixed_expected_rows(args.epochs, args.infer_ticks, args.learn_ticks, args.eval_ticks, args.alpha, args.gamma)
    compare_curve(read_curve(args.csv), want, args.tol)
    print('PASS supervised fixed RTL learning curve matches PCNetNLayer')

# Supervised Grid
# Source: 02_scripts/check_supervised_grid_trace.py
# Compare parameterized supervised RTL grid trace against PCNetNLayer.
def supervised_grid_build_teacher(k0: int, k1: int, k2: int):
    b = np.zeros((k1, k2), dtype=np.float64)
    a = np.zeros((k0, k1), dtype=np.float64)
    for i in range(k1):
        row_type = i % 4
        j0 = 0 if k2 == 1 else i % k2
        j1 = 0 if k2 == 1 else (i + 1) % k2
        if row_type == 0:
            b[i, j0] = 1.0
            if k2 > 1:
                b[i, j1] = -0.2
        elif row_type == 1:
            b[i, j0] = -0.15
            if k2 > 1:
                b[i, j1] = 0.95
        elif row_type == 2:
            b[i, j0] = 0.7
            if k2 > 1:
                b[i, j1] = 0.25
        else:
            b[i, j0] = 0.2
            if k2 > 1:
                b[i, j1] = 0.8
    for o in range(k0):
        row_type = o % 3
        base = 0 if k1 <= 4 else 2 * o % k1
        if row_type == 0:
            vals = [(0, 0.9), (1, -0.45), (2, 0.3)]
        elif row_type == 1:
            vals = [(0, -0.7), (1, 0.85), (3, 0.25)]
        else:
            vals = [(0, 0.5), (1, 0.6), (2, -0.2), (3, 0.35)]
        for off, val in vals:
            if base + off < k1:
                a[o, base + off] = val
    return (a, b)

def supervised_grid_build_dataset(k0: int, k1: int, k2: int, n_samples: int):
    a, b = supervised_grid_build_teacher(k0, k1, k2)
    x = np.zeros((n_samples, k2), dtype=np.float64)
    for s in range(n_samples):
        for j in range(k2):
            raw = (s * 17 + j * 11) % 25 - 12
            x[s, j] = raw / 10.0
    h = np.maximum(0.0, x @ b.T)
    y = h @ a.T
    return (x, y)

def supervised_grid_make_net(k0: int, k1: int, k2: int, alpha: float, gamma: float) -> PCNetNLayer:
    return PCNetNLayer(k_lut=[k0, k1, k2], act_lut=['linear', 'relu', 'linear'], gamma=gamma, alpha=alpha, seed=0, rtl_init=True, gen_k_lut=[8, 64, 64], bias_init_scale=0.0, top_rtl_width=True)

def supervised_grid_eval_mse(net: PCNetNLayer, x, y, gamma: float, eval_ticks: int) -> float:
    net.set_rates(alpha=0.0, gamma=gamma)
    acc = 0.0
    for xs, ys in zip(x, y):
        for _ in range(eval_ticks):
            net.tick_parallel(xs, None, clamp_top=True, clamp_bottom=False)
        diff = net.x0 - ys
        acc += float(np.dot(diff, diff)) / y.shape[1]
    return acc / len(x)

def supervised_grid_expected_rows(args) -> list[tuple[int, float]]:
    x, y = supervised_grid_build_dataset(args.k0, args.k1, args.k2, args.samples)
    net = supervised_grid_make_net(args.k0, args.k1, args.k2, args.alpha, args.gamma)
    rows = [(0, supervised_grid_eval_mse(net, x, y, args.gamma, args.eval_ticks))]
    for ep in range(args.epochs):
        for xs, ys in zip(x, y):
            net.set_rates(alpha=0.0, gamma=args.gamma)
            for _ in range(args.infer_ticks):
                net.tick_parallel(xs, ys, clamp_top=True, clamp_bottom=True)
            net.set_rates(alpha=args.alpha, gamma=args.gamma)
            for _ in range(args.learn_ticks):
                net.tick_parallel(xs, ys, clamp_top=True, clamp_bottom=True)
        rows.append((ep + 1, supervised_grid_eval_mse(net, x, y, args.gamma, args.eval_ticks)))
    return rows

def supervised_grid_main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', default='runs/supervised_grid_trace.csv')
    add_shape_args(parser, required=False, defaults=(3, 4, 2))
    parser.add_argument('--samples', type=int, default=8)
    add_learning_args(parser, epochs=3, infer_ticks=10, learn_ticks=2, eval_ticks=20, alpha=0.05, gamma=0.1, tol=5e-05)
    args = parser.parse_args()
    compare_curve(read_curve(args.csv), supervised_grid_expected_rows(args), args.tol)
    print('PASS supervised grid RTL learning curve matches PCNetNLayer')

# Supervised Sequence
# Source: 02_scripts/check_supervised_sequence_file_trace.py
# Compare persistent multi-update RTL sequence trace against PCNetNLayer.
def supervised_sequence_load_sequence(path: str, k2: int, k0: int, updates: int, samples_per_update: int) -> tuple[np.ndarray, np.ndarray]:
    data = np.loadtxt(path, dtype=np.float64)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    supervised_sequence_expected_rows = updates * samples_per_update
    expected_cols = k2 + k0
    if data.shape != (supervised_sequence_expected_rows, expected_cols):
        raise ValueError(f'{path} has shape {data.shape}, expected {(supervised_sequence_expected_rows, expected_cols)}')
    x = data[:, :k2].reshape(updates, samples_per_update, k2)
    y = data[:, k2:].reshape(updates, samples_per_update, k0)
    return (x, y)

def supervised_sequence_make_net(k0: int, k1: int, k2: int, alpha: float, gamma: float) -> PCNetNLayer:
    return PCNetNLayer(k_lut=[k0, k1, k2], act_lut=['linear', 'relu', 'linear'], gamma=gamma, alpha=alpha, seed=0, rtl_init=True, gen_k_lut=[8, 64, 64], bias_init_scale=0.0, top_rtl_width=True)

def supervised_sequence_eval_update(net: PCNetNLayer, x: np.ndarray, y: np.ndarray, gamma: float, eval_ticks: int) -> float:
    net.set_rates(alpha=0.0, gamma=gamma)
    acc = 0.0
    for xs, ys in zip(x, y):
        for _ in range(eval_ticks):
            net.tick_parallel(xs, None, clamp_top=True, clamp_bottom=False)
        diff = net.x0 - ys
        acc += float(np.dot(diff, diff)) / y.shape[1]
    return acc / len(x)

def supervised_sequence_expected_rows(args) -> list[tuple[int, float]]:
    x, y = supervised_sequence_load_sequence(args.data, args.k2, args.k0, args.updates, args.samples_per_update)
    net = supervised_sequence_make_net(args.k0, args.k1, args.k2, args.alpha, args.gamma)
    rows = [(-1, supervised_sequence_eval_update(net, x[0], y[0], args.gamma, args.eval_ticks))]
    for update_idx in range(args.updates):
        for xs, ys in zip(x[update_idx], y[update_idx]):
            net.set_rates(alpha=0.0, gamma=args.gamma)
            for _ in range(args.infer_ticks):
                net.tick_parallel(xs, ys, clamp_top=True, clamp_bottom=True)
            net.set_rates(alpha=args.alpha, gamma=args.gamma)
            for _ in range(args.learn_ticks):
                net.tick_parallel(xs, ys, clamp_top=True, clamp_bottom=True)
        rows.append((update_idx, supervised_sequence_eval_update(net, x[update_idx], y[update_idx], args.gamma, args.eval_ticks)))
    return rows

def supervised_sequence_main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', required=True)
    parser.add_argument('--data', required=True)
    add_shape_args(parser, required=True)
    parser.add_argument('--updates', type=int, required=True)
    parser.add_argument('--samples-per-update', type=int, required=True)
    add_learning_args(parser, epochs=None, infer_ticks=10, learn_ticks=2, eval_ticks=16, alpha=0.03, gamma=0.06, tol=5e-05)
    args = parser.parse_args()
    compare_curve(read_curve(args.csv, index_field='update'), supervised_sequence_expected_rows(args), args.tol, index_name='update')
    print('PASS persistent sequence RTL learning curve matches PCNetNLayer')

# Supervised Sequence4
# Source: 02_scripts/check_supervised_sequence_file_trace4.py
# Compare four-layer persistent RTL sequence trace against PCNetNLayer.
def supervised_sequence4_load_sequence(path: str, k3: int, k0: int, updates: int, samples_per_update: int):
    data = np.loadtxt(path, dtype=np.float64)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    expected = (updates * samples_per_update, k3 + k0)
    if data.shape != expected:
        raise ValueError(f'{path} has shape {data.shape}, expected {expected}')
    x = data[:, :k3].reshape(updates, samples_per_update, k3)
    y = data[:, k3:].reshape(updates, samples_per_update, k0)
    return (x, y)

def supervised_sequence4_make_net(args) -> PCNetNLayer:
    return PCNetNLayer(k_lut=[args.k0, args.k1, args.k2, args.k3], act_lut=['linear', 'relu', 'relu', 'linear'], gamma=args.gamma, alpha=args.alpha, seed=0, rtl_init=True, gen_k_lut=[8, 256, 256, 32], bias_init_scale=0.0, top_rtl_width=True)

def supervised_sequence4_eval_update(net: PCNetNLayer, x: np.ndarray, y: np.ndarray, gamma: float, eval_ticks: int) -> float:
    net.set_rates(alpha=0.0, gamma=gamma)
    acc = 0.0
    for xs, ys in zip(x, y):
        for _ in range(eval_ticks):
            net.tick_parallel(xs, None, clamp_top=True, clamp_bottom=False)
        diff = net.x0 - ys
        acc += float(np.dot(diff, diff)) / y.shape[1]
    return acc / len(x)

def supervised_sequence4_expected_rows(args) -> list[tuple[int, float]]:
    x, y = supervised_sequence4_load_sequence(args.data, args.k3, args.k0, args.updates, args.samples_per_update)
    net = supervised_sequence4_make_net(args)
    rows = [(-1, supervised_sequence4_eval_update(net, x[0], y[0], args.gamma, args.eval_ticks))]
    for update_idx in range(args.updates):
        for xs, ys in zip(x[update_idx], y[update_idx]):
            net.set_rates(alpha=0.0, gamma=args.gamma)
            for _ in range(args.infer_ticks):
                net.tick_parallel(xs, ys, clamp_top=True, clamp_bottom=True)
            net.set_rates(alpha=args.alpha, gamma=args.gamma)
            for _ in range(args.learn_ticks):
                net.tick_parallel(xs, ys, clamp_top=True, clamp_bottom=True)
        rows.append((update_idx, supervised_sequence4_eval_update(net, x[update_idx], y[update_idx], args.gamma, args.eval_ticks)))
    return rows

def supervised_sequence4_main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', required=True)
    parser.add_argument('--data', required=True)
    add_shape_args(parser, required=False, defaults=(1, 16, 16))
    parser.add_argument('--k3', type=int, default=23)
    parser.add_argument('--updates', type=int, default=2)
    parser.add_argument('--samples-per-update', type=int, default=6)
    add_learning_args(parser, epochs=None, infer_ticks=8, learn_ticks=2, eval_ticks=10, alpha=0.02, gamma=0.05, tol=5e-05)
    args = parser.parse_args()
    compare_curve(read_curve(args.csv, index_field='update'), supervised_sequence4_expected_rows(args), args.tol, index_name='update')
    print('PASS four-layer persistent RTL learning curve matches PCNetNLayer')

# Deep Scheduler
# Source: 02_scripts/check_deep_scheduler_trace.py
# Check narrow/deep pc_network_nlayer scheduler traces.
deep_scheduler_FIELDS = ['x0', 'x1_0', 'x1_mid', 'x2_0', 'x2_mid', 'x3_0', 'x3_mid', 'x4_0', 'back0_0_0', 'l0_w00', 'l1_w00', 'l2_w00']

def deep_scheduler_x_top() -> np.ndarray:
    return np.asarray([0.03 * float(j % 11 - 5) for j in range(23)], dtype=np.float64)

def deep_scheduler_make_net(h: int) -> PCNetNLayer:
    net = PCNetNLayer(k_lut=[1, h, h, h, 23], act_lut=['linear', 'relu', 'relu', 'relu', 'linear'], gamma=0.1, alpha=0.05, seed=0, rtl_init=True, gen_k_lut=[8, 256, 256, 32, 23], bias_init_scale=0.0, top_rtl_width=True)
    net.layers[3].W.fill(0.0)
    net.layers[4].W.fill(0.0)
    return net

def deep_scheduler_snapshot(net: PCNetNLayer, tick: int, h: int) -> dict[str, float]:
    mid = h // 2
    return {'tick': float(tick), 'x0': float(net.layers[0].x_state[0]), 'x1_0': float(net.layers[1].x_state[0]), 'x1_mid': float(net.layers[1].x_state[mid]), 'x2_0': float(net.layers[2].x_state[0]), 'x2_mid': float(net.layers[2].x_state[mid]), 'x3_0': float(net.layers[3].x_state[0]), 'x3_mid': float(net.layers[3].x_state[mid]), 'x4_0': float(net.layers[4].x_state[0]), 'back0_0_0': float(net.layers[0].back_nk[0, 0]), 'l0_w00': float(net.layers[0].W[0, 0]), 'l1_w00': float(net.layers[1].W[0, 0]), 'l2_w00': float(net.layers[2].W[0, 0])}

def deep_scheduler_expected_rows(h: int) -> list[dict[str, float]]:
    net = deep_scheduler_make_net(h)
    rows = []
    seq = [(0.05, True), (0.05, True), (0.0, False)]
    for tick, (alpha, clamp_bottom) in enumerate(seq, start=1):
        net.set_rates(alpha=alpha, gamma=0.1)
        net.tick_parallel(deep_scheduler_x_top(), np.asarray([0.12]), clamp_top=True, clamp_bottom=clamp_bottom)
        rows.append(deep_scheduler_snapshot(net, tick, h))
    return rows

def deep_scheduler_main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', required=True)
    parser.add_argument('--h', type=int, required=True)
    parser.add_argument('--tol', type=float, default=1e-05)
    args = parser.parse_args()
    got_rows = read_csv_rows(args.csv)
    want_rows = deep_scheduler_expected_rows(args.h)
    compare_fields(got_rows, want_rows, deep_scheduler_FIELDS, args.tol)
    print('PASS deep scheduler RTL matches PCNetNLayer')

# Four Layer
# Source: 02_scripts/check_four_layer_256_smoke.py
# Compare the minimal 256-wide RTL smoke trace against PCNetNLayer.
def four_layer_x_top() -> np.ndarray:
    return np.asarray([0.05 * float(j - 11) for j in range(23)], dtype=np.float64)

def four_layer_y_bottom() -> np.ndarray:
    return np.asarray([0.15], dtype=np.float64)

def four_layer_make_net() -> PCNetNLayer:
    return PCNetNLayer(k_lut=[1, 256, 256, 23], act_lut=['linear', 'relu', 'relu', 'linear'], gamma=0.05, alpha=0.002, seed=0, rtl_init=True, gen_k_lut=[8, 256, 256, 32], bias_init_scale=0.0, top_rtl_width=True)

def four_layer_mse(net: PCNetNLayer) -> float:
    d = net.x0 - four_layer_y_bottom()
    return float(np.dot(d, d))

def four_layer_expected_rows() -> list[tuple[str, float, float]]:
    net = four_layer_make_net()
    xt = four_layer_x_top()
    yb = four_layer_y_bottom()
    net.set_rates(alpha=0.0, gamma=0.05)
    net.tick_parallel(xt, None, clamp_top=True, clamp_bottom=False)
    rows = [('eval_before', four_layer_mse(net), float(net.x0[0]))]
    net.set_rates(alpha=0.0, gamma=0.05)
    net.tick_parallel(xt, yb, clamp_top=True, clamp_bottom=True)
    net.set_rates(alpha=0.002, gamma=0.05)
    net.tick_parallel(xt, yb, clamp_top=True, clamp_bottom=True)
    net.set_rates(alpha=0.0, gamma=0.05)
    net.tick_parallel(xt, None, clamp_top=True, clamp_bottom=False)
    rows.append(('eval_after', four_layer_mse(net), float(net.x0[0])))
    return rows

def four_layer_main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', required=True)
    parser.add_argument('--tol', type=float, default=0.001)
    args = parser.parse_args()
    with Path(args.csv).open(newline='') as f:
        got = [(r['phase'], float(r['mse']), float(r['x0'])) for r in csv.DictReader(f)]
    want = four_layer_expected_rows()
    max_abs = 0.0
    failures = []
    for (gp, gm, gx), (wp, wm, wx) in zip(got, want):
        mse_err = abs(gm - wm)
        x0_err = abs(gx - wx)
        max_abs = max(max_abs, mse_err, x0_err)
        if gp != wp or mse_err > args.tol or x0_err > args.tol:
            failures.append((gp, gm, gx, wp, wm, wx, mse_err, x0_err))
    print(f'rows={len(got)} max_abs_error={max_abs:.9g} tol={args.tol:g}')
    if len(got) != len(want):
        print(f'FAIL row count got={len(got)} expected={len(want)}')
        raise SystemExit(1)
    if failures:
        for gp, gm, gx, wp, wm, wx, me, xe in failures:
            print(f'FAIL got_phase={gp} got_mse={gm:.9g} got_x0={gx:.9g} expected_phase={wp} expected_mse={wm:.9g} expected_x0={wx:.9g} mse_abs={me:.9g} x0_abs={xe:.9g}')
        raise SystemExit(1)
    print('PASS minimal 256 RTL smoke matches PCNetNLayer')

# Pcnet Nlayer
# Source: 02_scripts/check_pcnet_nlayer.py
# Smoke checks for the general PCNetNLayer reference.
def pcnet_nlayer_compare_three_layer_parallel() -> None:
    kwargs = dict(k_lut=[3, 4, 2], act_lut=['linear', 'relu', 'linear'], gamma=0.1, alpha=0.05, seed=0, rtl_init=True, gen_k_lut=[8, 64, 64], bias_init_scale=0.0)
    net3 = PCNet3Layer(**kwargs)
    netn = PCNetNLayer(**kwargs, top_rtl_width=False)
    x_top = np.array([0.7, -0.2], dtype=np.float64)
    y_bottom = np.array([0.1, -0.3, 0.2], dtype=np.float64)
    for _ in range(8):
        net3.tick_parallel(x_top, y_bottom, clamp_top=True, clamp_bottom=True)
        netn.tick_parallel(x_top, y_bottom, clamp_top=True, clamp_bottom=True)
    checks = {'x0': (net3.x0, netn.x0), 'layer0.W': (net3.layer0.W, netn.layers[0].W), 'layer1.W': (net3.layer1.W, netn.layers[1].W), 'layer2.x': (net3.layer2.x_state, netn.layers[2].x_state)}
    for name, (a, b) in checks.items():
        max_abs = float(np.max(np.abs(a - b))) if a.size else 0.0
        print(f'{name}: max_abs={max_abs:.9g}')
        if not np.allclose(a, b):
            raise AssertionError(f'PCNetNLayer diverged from PCNet3Layer for {name}')

def pcnet_nlayer_smoke_four_layer() -> None:
    net = PCNetNLayer(k_lut=[2, 3, 4, 2], act_lut=['linear', 'relu', 'relu', 'linear'], gamma=0.05, alpha=0.02, seed=1, rtl_init=True)
    x_top = np.array([0.2, -0.4], dtype=np.float64)
    y_bottom = np.array([0.1, -0.2], dtype=np.float64)
    for _ in range(4):
        net.tick_parallel(x_top, y_bottom, clamp_top=True, clamp_bottom=True)
    assert net.x0.shape == (2,)
    assert len(net.layers) == 4
    print(f'four_layer_x0={net.x0}')

def pcnet_nlayer_main() -> None:
    pcnet_nlayer_compare_three_layer_parallel()
    pcnet_nlayer_smoke_four_layer()
    print('PASS PCNetNLayer checks')

# Synth Pcnet 256
# Source: 02_scripts/check_synth_pcnet_256.py
# Run a Yosys full-fabric elaboration check for 1->256->256->23.
synth_pcnet_256_ROOT = Path(__file__).resolve().parents[1]

def synth_pcnet_256_main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--script', default='02_scripts/synth_pcnet_256_yosys.ys')
    parser.add_argument('--log', default='runs/synth_pcnet_256_yosys.log')
    args = parser.parse_args()
    log_path = synth_pcnet_256_ROOT / args.log
    log_path.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(['yosys', '-s', args.script], cwd=synth_pcnet_256_ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    log_path.write_text(result.stdout)
    print(result.stdout[-4000:], end='')
    if result.returncode != 0:
        print(f'\nFAIL yosys returned {result.returncode}; full log: {log_path.relative_to(synth_pcnet_256_ROOT)}')
        raise SystemExit(result.returncode)
    print(f'\nPASS full 1->256->256->23 fabric elaborates in Yosys; log: {log_path.relative_to(synth_pcnet_256_ROOT)}')

# Theta Init
# Source: 02_scripts/check_theta_init_mapping.py
# Verify theta_init_pkg selected indices against the Python RNG recipe.
theta_init_ROOT = Path(__file__).resolve().parents[1]
theta_init_PKG = theta_init_ROOT / '03_rtl' / 'includes' / 'theta_init_pkg.sv'

def theta_init_f32_bits(x: np.float32) -> str:
    return f"{struct.unpack('>I', struct.pack('>f', float(x)))[0]:08X}"

def theta_init_expected_tables() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    tables = {}
    for name, shape in [('THETA_L0', (8, 256)), ('THETA_L1', (256, 256)), ('THETA_L2', (256, 32))]:
        raw = rng.standard_normal(shape)
        tables[name] = (raw.astype(np.float32) * np.float32(0.1)).astype(np.float32)
    return tables

def theta_init_parse_pkg_bits(text: str, table: str, i: int, j: int) -> str:
    row_match = re.search(f"{i}:\\s*'\\{{([^}}]+)\\}}", theta_init_table_block(text, table), flags=re.S)
    if not row_match:
        raise ValueError(f'missing {table}[{i}]')
    values = re.findall("32'h([0-9A-Fa-f]{8})", row_match.group(1))
    if j >= len(values):
        raise ValueError(f'missing {table}[{i}][{j}]')
    return values[j].upper()

def theta_init_table_block(text: str, table: str) -> str:
    start = text.index(f'{table} ')
    next_match = re.search('\\n\\s*localparam logic \\[31:0\\] THETA_L', text[start + 1:])
    end = len(text) if next_match is None else start + 1 + next_match.start()
    return text[start:end]

def theta_init_main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--tol', type=float, default=0.0, help='unused; bits are compared exactly')
    args = parser.parse_args()
    del args
    text = theta_init_PKG.read_text()
    tables = theta_init_expected_tables()
    probes = [('THETA_L0', 0, 0), ('THETA_L0', 0, 127), ('THETA_L0', 0, 255), ('THETA_L0', 7, 0), ('THETA_L0', 7, 255), ('THETA_L1', 0, 0), ('THETA_L1', 0, 127), ('THETA_L1', 127, 127), ('THETA_L1', 255, 0), ('THETA_L1', 255, 255), ('THETA_L2', 0, 0), ('THETA_L2', 0, 31), ('THETA_L2', 127, 31), ('THETA_L2', 255, 0), ('THETA_L2', 255, 31)]
    failures = []
    for table, i, j in probes:
        got = theta_init_parse_pkg_bits(text, table, i, j)
        want = theta_init_f32_bits(tables[table][i, j])
        if got != want:
            failures.append((table, i, j, got, want))
    print(f'probes={len(probes)} failures={len(failures)}')
    if failures:
        for table, i, j, got, want in failures:
            print(f"FAIL {table}[{i}][{j}] got=32'h{got} expected=32'h{want}")
        raise SystemExit(1)
    print('PASS theta_init_pkg selected indices match Python RNG mapping')

# Kernel Query
# Compare frozen runner-kernel RTL query traces against PCNetNLayer artifacts.
def kernel_query_main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', required=True)
    parser.add_argument('--artifact', required=True)
    parser.add_argument('--k0', type=int, required=True)
    parser.add_argument('--scale', type=float, default=1.0)
    parser.add_argument('--tol', type=float, default=5e-04)
    args = parser.parse_args()

    artifact = np.load(args.artifact)
    want = np.asarray(artifact['pcnet_outputs'], dtype=np.float64)
    if want.ndim == 1:
        want = want.reshape(-1, 1)
    if want.shape[1] != args.k0:
        raise ValueError(f"{args.artifact} has k0={want.shape[1]}, expected {args.k0}")

    got_rows = []
    with Path(args.csv).open(newline='') as f:
        for row in csv.DictReader(f):
            got_rows.append([float(row[f'x0_{i}']) * args.scale for i in range(args.k0)])
    got = np.asarray(got_rows, dtype=np.float64)
    if got.shape != want.shape:
        raise ValueError(f"{args.csv} has shape {got.shape}, expected {want.shape}")

    delta = np.abs(got - want)
    max_abs = float(np.max(delta)) if delta.size else 0.0
    mean_abs = float(np.mean(delta)) if delta.size else 0.0
    print(f'rows={got.shape[0]} max_abs_error={max_abs:.9g} mean_abs_error={mean_abs:.9g} tol={args.tol:g}')
    if max_abs > args.tol:
        sample, col = np.unravel_index(int(np.argmax(delta)), delta.shape)
        print(
            f'FAIL sample={sample} col={col} got={got[sample, col]:.9g} '
            f'expected={want[sample, col]:.9g} abs={delta[sample, col]:.9g}'
        )
        raise SystemExit(1)
    print('PASS frozen kernel RTL query trace matches PCNetNLayer artifact')

CHECKS = {
    'cartpole-aif-scalar-rtl': cartpole_aif_scalar_rtl_main,
    'cartpole-aif-terms': cartpole_aif_terms_main,
    'cartpole-machine-trace': cartpole_machine_trace_main,
    'cartpole-online-env-loop-rtl': cartpole_online_env_loop_rtl_main,
    'cartpole-online-learning-audit-rtl': cartpole_online_learning_audit_rtl_main,
    'cartpole-online-ops': cartpole_online_ops_main,
    'cartpole-online-mixed-top-rtl': cartpole_online_mixed_top_rtl_main,
    'cartpole-online-top-rtl': cartpole_online_top_rtl_main,
    'cartpole-online-value-rtl': cartpole_online_value_rtl_main,
    'deep-scheduler': deep_scheduler_main,
    'four-layer': four_layer_main,
    'kernel-query': kernel_query_main,
    'layer': layer_contract_main,
    'layer-contract': layer_contract_main,
    'network': network_tick_main,
    'network-tick': network_tick_main,
    'neuron': neuron_tick_main,
    'neuron-contract': neuron_contract_main,
    'neuron-tick': neuron_tick_main,
    'online-engine': online_engine_main,
    'pcnet-nlayer': pcnet_nlayer_main,
    'supervised-file': supervised_file_main,
    'supervised-fixed': supervised_fixed_main,
    'supervised-grid': supervised_grid_main,
    'supervised-sequence': supervised_sequence_main,
    'supervised-sequence-file': supervised_sequence_main,
    'supervised-sequence4': supervised_sequence4_main,
    'synth-pcnet-256': synth_pcnet_256_main,
    'theta-init': theta_init_main,
}
NO_ARG_CHECKS = {'pcnet-nlayer'}

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run one RTL trace checker; remaining args are passed through.",
        add_help=False,
    )
    parser.add_argument("--kind", required=True, choices=sorted(CHECKS))
    if len(sys.argv) == 1 or sys.argv[1:] in (["-h"], ["--help"]):
        parser.print_help()
        return
    args, rest = parser.parse_known_args()
    if args.kind in NO_ARG_CHECKS and any(arg in ("-h", "--help") for arg in rest):
        print(f"usage: {Path(sys.argv[0]).name} --kind {args.kind}")
        print("\nThis checker does not define additional command-line options.")
        return
    old_argv = sys.argv[:]
    try:
        sys.argv = [old_argv[0], *rest]
        CHECKS[args.kind]()
    finally:
        sys.argv = old_argv


if __name__ == "__main__":
    main()
