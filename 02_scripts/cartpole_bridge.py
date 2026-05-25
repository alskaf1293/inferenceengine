#!/usr/bin/env python3
"""Consolidated CartPole PC bridge reports and diagnostics."""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "01_python_rtl"))
from run_cartpole_millidge import (
    ACTION_SIZE,
    STATE_SIZE,
    BPMLP,
    BPPolicyModel,
    BPValueModel,
    PCValueModel,
)

diagnose_ACTION_SIZE = ACTION_SIZE
diagnose_STATE_SIZE = STATE_SIZE


# Report
# Source: 02_scripts/exp_cartpole_pc_bridge.py
# CartPole PC bridge comparison report.
report_SEEDS = (1, 7, 21, 42, 84)
report_EPISODES = 2000

@dataclass(frozen=True)
class report_RunSpec:
    key: str
    label: str
    filename_template: str
    args: tuple[str, ...]

    def path(self, runs_dir: Path, seed: int) -> Path:
        return runs_dir / self.filename_template.format(seed=seed)
report_RUNS = (report_RunSpec(key='bp_bp', label='BP value / BP policy', filename_template='sweep_bp_bp_seed{seed}_2000.csv', args=('--value-backend', 'bp', '--policy-backend', 'bp')), report_RunSpec(key='pc_bp_fast', label='PC value / BP policy', filename_template='sweep_pc_bp_nudgefast_seed{seed}_2000.csv', args=('--value-backend', 'pc', '--policy-backend', 'bp', '--pc-gradient-mode', 'pc_nudge_gated_fast')), report_RunSpec(key='pc_pc_fast', label='PC value / PC policy', filename_template='sweep_pc_pc_fast_seed{seed}_2000.csv', args=('--value-backend', 'pc', '--policy-backend', 'pc', '--pc-gradient-mode', 'pc_nudge_gated_fast', '--pc-policy-gradient-mode', 'fast')))

def report_rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    out = np.empty_like(values, dtype=np.float64)
    acc = 0.0
    for idx, value in enumerate(values):
        acc += value
        if idx >= window:
            acc -= values[idx - window]
        out[idx] = acc / min(idx + 1, window)
    return out

def report_run_missing(args: argparse.Namespace, specs: tuple[report_RunSpec, ...]) -> None:
    script = Path('01_python_rtl/run_cartpole_millidge.py')
    for spec in specs:
        for seed in args.seeds:
            out_csv = spec.path(args.runs_dir, seed)
            if out_csv.exists() and out_csv.stat().st_size > 0 and (not args.force):
                continue
            cmd = [sys.executable, str(script), 'hybrid', '--episodes', str(args.episodes), '--seed', str(seed), '--device', args.device, '--out-csv', str(out_csv), '--infotime', str(args.infotime), *spec.args]
            print('Running', spec.key, 'seed', seed)
            subprocess.run(cmd, check=True)

def report_summarize(args: argparse.Namespace, specs: tuple[report_RunSpec, ...]) -> pd.DataFrame:
    rows = []
    for spec in specs:
        for seed in args.seeds:
            path = spec.path(args.runs_dir, seed)
            if not path.exists() or path.stat().st_size == 0:
                print(f'Missing {path}')
                continue
            df = pd.read_csv(path)
            rewards = df['reward'].to_numpy(dtype=np.float64)
            avg50 = float(np.mean(rewards[-50:]))
            avg100 = float(np.mean(rewards[-100:]))
            first_solved = ''
            roll100 = report_rolling_mean(rewards, 100)
            solved = np.where(roll100 >= 195.0)[0]
            if len(solved):
                first_solved = int(solved[0] + 1)
            rows.append({'run_key': spec.key, 'run_label': spec.label, 'seed': seed, 'episodes': len(rewards), 'final_avg50': avg50, 'final_avg100': avg100, 'best': int(np.max(rewards)), 'first_ep_avg100_ge_195': first_solved, 'csv': str(path)})
    summary = pd.DataFrame(rows)
    if summary.empty:
        return summary
    args.runs_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.runs_dir / 'cartpole_bridge_summary.csv'
    summary.to_csv(summary_path, index=False, quoting=csv.QUOTE_MINIMAL)
    print(f'Wrote {summary_path}')
    aggregate = summary.groupby(['run_key', 'run_label'], sort=False).agg(seeds=('seed', 'count'), mean_avg50=('final_avg50', 'mean'), std_avg50=('final_avg50', 'std'), mean_avg100=('final_avg100', 'mean'), mean_best=('best', 'mean')).reset_index()
    aggregate_path = args.runs_dir / 'cartpole_bridge_aggregate.csv'
    aggregate.to_csv(aggregate_path, index=False, quoting=csv.QUOTE_MINIMAL)
    print(f'Wrote {aggregate_path}')
    print(aggregate.to_string(index=False, float_format=lambda x: f'{x:.2f}'))
    return summary

def report_plot_curves(args: argparse.Namespace, specs: tuple[report_RunSpec, ...]) -> None:
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    colors = {'bp_bp': '#333333', 'pc_bp_fast': '#0072B2', 'pc_pc_fast': '#D55E00'}
    for spec in specs:
        curves = []
        episode_axis = None
        for seed in args.seeds:
            path = spec.path(args.runs_dir, seed)
            if not path.exists() or path.stat().st_size == 0:
                continue
            df = pd.read_csv(path)
            rewards = df['reward'].to_numpy(dtype=np.float64)
            curves.append(report_rolling_mean(rewards, args.window))
            episode_axis = df['episode'].to_numpy(dtype=np.int64)
        if not curves:
            continue
        stacked = np.vstack(curves)
        mean = stacked.mean(axis=0)
        stderr = stacked.std(axis=0, ddof=1) / np.sqrt(stacked.shape[0]) if stacked.shape[0] > 1 else np.zeros_like(mean)
        color = colors.get(spec.key)
        ax.plot(episode_axis, mean, label=spec.label, linewidth=2.2, color=color)
        ax.fill_between(episode_axis, mean - stderr, mean + stderr, color=color, alpha=0.16, linewidth=0)
    ax.axhline(195, color='#777777', linestyle='--', linewidth=1.2, label='CartPole solved threshold')
    ax.set_xlabel('Episode')
    ax.set_ylabel(f'Reward, rolling mean ({args.window})')
    ax.set_title('CartPole Active-Inference PC Bridge')
    ax.grid(True, linewidth=0.6, alpha=0.35)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    out_path = args.out_dir / 'cartpole_bridge_learning_curves.png'
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f'Wrote {out_path}')

def report_parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs-dir', type=Path, default=Path('python_runs'))
    parser.add_argument('--out-dir', type=Path, default=Path('figures'))
    parser.add_argument('--episodes', type=int, default=report_EPISODES)
    parser.add_argument('--seeds', type=int, nargs='+', default=list(report_SEEDS))
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='cuda')
    parser.add_argument('--infotime', type=int, default=500)
    parser.add_argument('--window', type=int, default=50)
    parser.add_argument('--run-missing', action='store_true')
    parser.add_argument('--force', action='store_true')
    parser.add_argument('--only', choices=[spec.key for spec in report_RUNS], nargs='*')
    return parser.parse_args()

def report_main() -> None:
    args = report_parse_args()
    specs = tuple((spec for spec in report_RUNS if args.only is None or spec.key in args.only))
    args.runs_dir.mkdir(parents=True, exist_ok=True)
    if args.run_missing:
        report_run_missing(args, specs)
    report_summarize(args, specs)
    report_plot_curves(args, specs)

# Alignment
# Source: 02_scripts/exp_cartpole_pc_pc_alignment.py
# Short CartPole PC/PC alignment report.
alignment_ROOT = Path(__file__).resolve().parents[1]

@dataclass(frozen=True)
class alignment_RunSpec:
    key: str
    label: str
    filename_template: str
    args: tuple[str, ...]

    def path(self, runs_dir: Path, seed: int, episodes: int) -> Path:
        return runs_dir / self.filename_template.format(seed=seed, episodes=episodes)
alignment_RUNS = (alignment_RunSpec(key='pc_pc_fast', label='PC/PC CUDA fast bridge', filename_template='align_pc_pc_fast_seed{seed}_{episodes}.csv', args=('--value-backend', 'pc', '--policy-backend', 'pc', '--pc-gradient-mode', 'pc_nudge_gated_fast', '--pc-policy-gradient-mode', 'fast', '--device', 'cuda')), alignment_RunSpec(key='pc_pc_torch_tick', label='PC/PC Torch tick-faithful', filename_template='align_pc_pc_torchtick_seed{seed}_{episodes}.csv', args=('--value-backend', 'pc', '--policy-backend', 'pc', '--pc-gradient-mode', 'pc_nudge_gated_torch_tick', '--pc-policy-gradient-mode', 'torch_tick', '--device', 'cuda')), alignment_RunSpec(key='pc_pc_torch_tick_gated', label='PC/PC Torch tick-faithful gated policy', filename_template='align_pc_pc_torchtick_gated_seed{seed}_{episodes}.csv', args=('--value-backend', 'pc', '--policy-backend', 'pc', '--pc-gradient-mode', 'pc_nudge_gated_torch_tick', '--pc-policy-gradient-mode', 'torch_tick_gated', '--device', 'cuda')), alignment_RunSpec(key='pc_pc_numpy_tick', label='PC/PC NumPy tick-faithful', filename_template='align_pc_pc_numpytick_seed{seed}_{episodes}.csv', args=('--value-backend', 'pc', '--policy-backend', 'pc', '--pc-gradient-mode', 'pc_nudge_gated', '--pc-policy-gradient-mode', 'pc', '--pc-nudge-beta', '0.001', '--pc-infer', '300', '--max-infer-ticks', '300', '--no-adaptive-inference', '--device', 'cpu')))
alignment_RUN_BY_KEY = {run.key: run for run in alignment_RUNS}

def alignment_selected_runs(args: argparse.Namespace) -> tuple[alignment_RunSpec, ...]:
    unknown = sorted(set(args.modes) - set(alignment_RUN_BY_KEY))
    if unknown:
        raise ValueError(f"Unknown mode(s): {', '.join(unknown)}")
    return tuple((alignment_RUN_BY_KEY[key] for key in args.modes))

def alignment_run_missing(args: argparse.Namespace) -> None:
    script = alignment_ROOT / '01_python_rtl' / 'run_cartpole_millidge.py'
    args.runs_dir.mkdir(parents=True, exist_ok=True)
    for spec in alignment_selected_runs(args):
        for seed in args.seeds:
            out_csv = spec.path(args.runs_dir, seed, args.episodes)
            if out_csv.exists() and out_csv.stat().st_size > 0 and (not args.force):
                continue
            cmd = [sys.executable, str(script), 'hybrid', '--episodes', str(args.episodes), '--seed', str(seed), '--out-csv', str(out_csv), '--infotime', str(args.infotime or args.episodes), *spec.args]
            print(f'Running {spec.key} seed {seed}')
            subprocess.run(cmd, check=True)

def alignment_summarize(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for spec in alignment_selected_runs(args):
        for seed in args.seeds:
            path = spec.path(args.runs_dir, seed, args.episodes)
            if not path.exists() or path.stat().st_size == 0:
                print(f'Missing {path}')
                continue
            df = pd.read_csv(path)
            rewards = df['reward'].to_numpy(dtype=np.float64)
            rows.append({'mode': spec.key, 'label': spec.label, 'seed': seed, 'episodes': int(len(rewards)), 'avg_reward': float(np.mean(rewards)), 'final_avg50': float(np.mean(rewards[-50:])), 'best': int(np.max(rewards)), 'csv': str(path)})
    summary = pd.DataFrame(rows)
    if summary.empty:
        return (summary, pd.DataFrame())
    aggregate = summary.groupby(['mode', 'label'], sort=False).agg(seeds=('seed', 'count'), mean_avg_reward=('avg_reward', 'mean'), std_avg_reward=('avg_reward', 'std'), mean_final_avg50=('final_avg50', 'mean'), std_final_avg50=('final_avg50', 'std'), mean_best=('best', 'mean'), max_best=('best', 'max')).reset_index()
    return (summary, aggregate)

def alignment_parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs-dir', type=Path, default=alignment_ROOT / 'python_runs')
    parser.add_argument('--episodes', type=int, default=50)
    parser.add_argument('--infotime', type=int, default=None)
    parser.add_argument('--seeds', type=int, nargs='+', default=[1, 7, 21, 42, 84])
    parser.add_argument('--modes', nargs='+', default=[run.key for run in alignment_RUNS], choices=[run.key for run in alignment_RUNS])
    parser.add_argument('--tag', type=str, default='')
    parser.add_argument('--run-missing', action='store_true')
    parser.add_argument('--force', action='store_true')
    return parser.parse_args()

def alignment_main() -> None:
    args = alignment_parse_args()
    if args.run_missing:
        alignment_run_missing(args)
    summary, aggregate = alignment_summarize(args)
    if summary.empty:
        print('No alignment CSVs found. Re-run with --run-missing.')
        return
    suffix = f'_{args.tag}' if args.tag else ''
    summary_path = args.runs_dir / f'pc_pc_alignment_summary_{args.episodes}{suffix}.csv'
    aggregate_path = args.runs_dir / f'pc_pc_alignment_aggregate_{args.episodes}{suffix}.csv'
    summary.to_csv(summary_path, index=False, quoting=csv.QUOTE_MINIMAL)
    aggregate.to_csv(aggregate_path, index=False, quoting=csv.QUOTE_MINIMAL)
    print(f'Wrote {summary_path}')
    print(f'Wrote {aggregate_path}')
    print(aggregate.to_string(index=False))

# Diagnose
# Source: 02_scripts/diagnose_pc_bridge_equivalence.py
# Diagnose fast PC bridge alignment with tick-faithful PC updates.
diagnose_ROOT = Path(__file__).resolve().parents[1]

@dataclass(frozen=True)
class diagnose_ModeSpec:
    key: str
    label: str
    gradient_mode: str
    device: str
diagnose_MODES = (diagnose_ModeSpec('pc', 'full-clamp PC', 'pc', 'cpu'), diagnose_ModeSpec('pc_nudge_gated', 'nudged gated PC ticks', 'pc_nudge_gated', 'cpu'), diagnose_ModeSpec('pc_nudge_gated_torch_tick', 'nudged gated Torch ticks', 'pc_nudge_gated_torch_tick', 'cuda'), diagnose_ModeSpec('pc_nudge_gated_torch_backvec', 'nudged gated Torch back-vector', 'pc_nudge_gated_torch_backvec', 'cuda'), diagnose_ModeSpec('pc_nudge_gated_torch_exactlocal', 'Torch exact local back-vector', 'pc_nudge_gated_torch_exactlocal', 'cuda'), diagnose_ModeSpec('pc_nudge_gated_fast', 'nudged gated CUDA bridge', 'pc_nudge_gated_fast', 'cuda'), diagnose_ModeSpec('bp_equiv_fast', 'exact BP bridge', 'bp_equiv_fast', 'cuda'))

def diagnose_flatten_grads(grads: dict[str, np.ndarray]) -> np.ndarray:
    return np.concatenate([grads[key].reshape(-1) for key in ('W0', 'b0', 'W1', 'b1')])

def diagnose_cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / (denom + 1e-12))

def diagnose_relerr(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(b - a) / (np.linalg.norm(a) + 1e-12))

def diagnose_make_pc(mode: diagnose_ModeSpec, args: argparse.Namespace) -> PCValueModel:
    device = torch.device(mode.device if mode.device == 'cuda' and torch.cuda.is_available() else 'cpu')
    return PCValueModel(hidden=args.hidden, lr=args.lr, discount=0.99, seed=args.seed, gamma_pc=args.gamma_pc, n_infer=args.infer_ticks, n_learn=10, n_query=args.query_ticks, adaptive_inference=False, settle_tol=1e-06, max_infer_ticks=args.infer_ticks, max_query_ticks=args.query_ticks, value_scale=1.0, init='from_bp', device=device, optimizer='adam', gradient_mode=mode.gradient_mode, nudge_beta=args.nudge_beta)

def diagnose_copy_pc_to_bp(pc: PCValueModel, hidden: int) -> BPMLP:
    bp = BPMLP(STATE_SIZE, hidden, ACTION_SIZE)
    with torch.no_grad():
        bp.fc1.weight.copy_(torch.as_tensor(pc.net.layer1.W, dtype=torch.float32))
        bp.fc1.bias.copy_(torch.as_tensor(pc.net.layer1.bias, dtype=torch.float32))
        bp.fc2.weight.copy_(torch.as_tensor(pc.net.layer0.W, dtype=torch.float32))
        bp.fc2.bias.copy_(torch.as_tensor(pc.net.layer0.bias, dtype=torch.float32))
    return bp

def diagnose_bp_batch_grads(bp: BPMLP, states: np.ndarray, targets: np.ndarray) -> dict[str, np.ndarray]:
    x = torch.as_tensor(states, dtype=torch.float32)
    y = torch.as_tensor(targets, dtype=torch.float32)
    loss = F.mse_loss(bp(x), y)
    bp.zero_grad()
    loss.backward()
    return {'W0': bp.fc2.weight.grad.detach().cpu().numpy().astype(np.float64), 'b0': bp.fc2.bias.grad.detach().cpu().numpy().astype(np.float64), 'W1': bp.fc1.weight.grad.detach().cpu().numpy().astype(np.float64), 'b1': bp.fc1.bias.grad.detach().cpu().numpy().astype(np.float64)}

def diagnose_pc_batch_grads(pc: PCValueModel, states: np.ndarray, targets: np.ndarray) -> dict[str, np.ndarray]:
    if pc.torch_tick:
        states_t = torch.as_tensor(states, dtype=torch.float32, device=pc.device)
        targets_t = torch.as_tensor(targets, dtype=torch.float32, device=pc.device)
        pred = pc._torch_tick_query(states_t, target=False, raw_units=True).detach()
        pred_norm = pred / pc.value_scale
        target_norm = targets_t / pc.value_scale
        if pc.gradient_mode == 'pc_nudge_gated_torch_exactlocal':
            out_delta = pred_norm - target_norm
            batch = states_t.shape[0]
            x1 = torch.full((batch, pc.tW1.shape[0]), 0.001, dtype=states_t.dtype, device=pc.device)
            x0 = torch.full((batch, pc.tW0.shape[0]), 0.001, dtype=states_t.dtype, device=pc.device)
            back0 = torch.zeros((batch, pc.tW1.shape[0]), dtype=states_t.dtype, device=pc.device)
            with torch.no_grad():
                for _ in range(pc.n_query):
                    mu1 = F.linear(states_t, pc.tW1, pc.tb1)
                    eps1 = x1 - mu1
                    x1 = x1 + pc.gamma_pc * (back0 - eps1)
                    hidden_phi = F.relu(x1)
                    mu0 = F.linear(hidden_phi, pc.tW0, pc.tb0)
                    eps0 = x0 - mu0
                    back0 = eps0 @ pc.tW0
                    x0 = x0 - pc.gamma_pc * eps0
                hidden_prime = (x1 > 0.0).float()
                hidden_delta = out_delta @ pc.tW0 * hidden_prime
                return {'W0': (out_delta.T @ hidden_phi / batch).detach().cpu().numpy().astype(np.float64), 'b0': out_delta.mean(dim=0).detach().cpu().numpy().astype(np.float64), 'W1': (hidden_delta.T @ states_t / batch).detach().cpu().numpy().astype(np.float64), 'b1': hidden_delta.mean(dim=0).detach().cpu().numpy().astype(np.float64)}
        beta = max(float(pc.nudge_beta), 1e-12)
        nudged = pred_norm + beta * (target_norm - pred_norm)
        batch = states_t.shape[0]
        x1 = torch.full((batch, pc.tW1.shape[0]), 0.001, dtype=states_t.dtype, device=pc.device)
        back0 = torch.zeros((batch, pc.tW1.shape[0]), dtype=states_t.dtype, device=pc.device)
        eps0 = torch.zeros((batch, pc.tW0.shape[0]), dtype=states_t.dtype, device=pc.device)
        eps1 = torch.zeros((batch, pc.tW1.shape[0]), dtype=states_t.dtype, device=pc.device)
        with torch.no_grad():
            for _ in range(pc.n_infer):
                mu1 = F.linear(states_t, pc.tW1, pc.tb1)
                eps1 = x1 - mu1
                x1 = x1 + pc.gamma_pc * (back0 - eps1)
                phi1 = F.relu(x1)
                mu0 = F.linear(phi1, pc.tW0, pc.tb0)
                eps0 = nudged - mu0
                back0 = eps0 @ pc.tW0
            hidden_phi = F.relu(x1)
            hidden_prime = (x1 > 0.0).float()
            hidden_signal = back0 if pc.gradient_mode == 'pc_nudge_gated_torch_backvec' else eps1
            gated_eps1 = hidden_signal * hidden_prime
            scale = 1.0 / beta
            return {'W0': (-scale * (eps0.T @ hidden_phi) / batch).detach().cpu().numpy().astype(np.float64), 'b0': (-scale * eps0.mean(dim=0)).detach().cpu().numpy().astype(np.float64), 'W1': (-scale * (gated_eps1.T @ states_t) / batch).detach().cpu().numpy().astype(np.float64), 'b1': (-scale * gated_eps1.mean(dim=0)).detach().cpu().numpy().astype(np.float64)}
    if pc.torch_fast:
        states_t = torch.as_tensor(states, dtype=torch.float32, device=pc.device)
        targets_t = torch.as_tensor(targets, dtype=torch.float32, device=pc.device)
        pred = pc._torch_forward(states_t, target=False, raw_units=True)
        if pc.gradient_mode == 'bp_equiv_fast':
            loss = F.mse_loss(pred, targets_t)
        else:
            pred_norm = pred / pc.value_scale
            target_norm = targets_t / pc.value_scale
            loss = 0.5 * ((pred_norm - target_norm) ** 2).sum(dim=1).mean()
        params = (pc.tW0, pc.tb0, pc.tW1, pc.tb1)
        for param in params:
            if param.grad is not None:
                param.grad = None
        loss.backward()
        return {'W0': pc.tW0.grad.detach().cpu().numpy().astype(np.float64), 'b0': pc.tb0.grad.detach().cpu().numpy().astype(np.float64), 'W1': pc.tW1.grad.detach().cpu().numpy().astype(np.float64), 'b1': pc.tb1.grad.detach().cpu().numpy().astype(np.float64)}
    grads = {'W0': np.zeros_like(pc.net.layer0.W), 'b0': np.zeros_like(pc.net.layer0.bias), 'W1': np.zeros_like(pc.net.layer1.W), 'b1': np.zeros_like(pc.net.layer1.bias)}
    for state, target in zip(states, targets):
        sample = pc._pc_gradient_single(state, target)
        for key in grads:
            grads[key] += sample[key]
    for key in grads:
        grads[key] /= len(states)
    return grads

def diagnose_run_frozen_batch(args: argparse.Namespace) -> pd.DataFrame:
    rng = np.random.default_rng(args.seed)
    states = (rng.standard_normal((args.batch_size, STATE_SIZE)) * args.state_scale).astype(np.float64)
    targets = (rng.standard_normal((args.batch_size, ACTION_SIZE)) * args.target_scale).astype(np.float64)
    reference_pc = diagnose_make_pc(diagnose_MODES[0], args)
    bp = diagnose_copy_pc_to_bp(reference_pc, args.hidden)
    bp_grads = diagnose_bp_batch_grads(bp, states, targets)
    bp_flat = diagnose_flatten_grads(bp_grads)
    with torch.no_grad():
        bp_forward = bp(torch.as_tensor(states, dtype=torch.float32)).cpu().numpy()
    rows = []
    for mode in diagnose_MODES:
        pc = diagnose_make_pc(mode, args)
        start = time.perf_counter()
        pred = pc.predict_np(states, target=False)
        forward_seconds = time.perf_counter() - start
        start = time.perf_counter()
        grads = diagnose_pc_batch_grads(pc, states, targets)
        grad_seconds = time.perf_counter() - start
        grad_flat = diagnose_flatten_grads(grads)
        optimal_scale = float(np.dot(bp_flat, grad_flat) / (np.dot(grad_flat, grad_flat) + 1e-12))
        scaled_grad_flat = optimal_scale * grad_flat
        row = {'mode': mode.key, 'label': mode.label, 'device': str(pc.device), 'batch_size': args.batch_size, 'hidden': args.hidden, 'query_ticks': args.query_ticks, 'infer_ticks': args.infer_ticks, 'nudge_beta': args.nudge_beta, 'forward_mse_vs_bp': float(np.mean((pred - bp_forward) ** 2)), 'forward_max_abs_vs_bp': float(np.max(np.abs(pred - bp_forward))), 'grad_cosine_vs_bp': diagnose_cosine(bp_flat, grad_flat), 'grad_relerr_vs_bp': diagnose_relerr(bp_flat, grad_flat), 'grad_norm_ratio_vs_bp': float(np.linalg.norm(grad_flat) / (np.linalg.norm(bp_flat) + 1e-12)), 'optimal_grad_scale_vs_bp': optimal_scale, 'scaled_grad_relerr_vs_bp': diagnose_relerr(bp_flat, scaled_grad_flat), 'forward_seconds': forward_seconds, 'grad_seconds': grad_seconds}
        for key in ('W0', 'b0', 'W1', 'b1'):
            row[f'{key}_cosine_vs_bp'] = diagnose_cosine(bp_grads[key].reshape(-1), grads[key].reshape(-1))
            row[f'{key}_relerr_vs_bp'] = diagnose_relerr(bp_grads[key].reshape(-1), grads[key].reshape(-1))
        rows.append(row)
    df = pd.DataFrame(rows)
    args.runs_dir.mkdir(parents=True, exist_ok=True)
    out = args.runs_dir / 'pc_bridge_equivalence.csv'
    df.to_csv(out, index=False, quoting=csv.QUOTE_MINIMAL)
    print(f'Wrote {out}')
    print(df[['mode', 'grad_cosine_vs_bp', 'grad_relerr_vs_bp', 'grad_norm_ratio_vs_bp', 'optimal_grad_scale_vs_bp', 'scaled_grad_relerr_vs_bp', 'forward_mse_vs_bp', 'grad_seconds']].to_string(index=False))
    return df

def diagnose_plot_alignment(args: argparse.Namespace, df: pd.DataFrame) -> None:
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    colors = ['#999999', '#0072B2', '#D55E00', '#333333']
    ax.bar(df['mode'], df['grad_cosine_vs_bp'], color=colors[:len(df)])
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel('Gradient cosine vs BP')
    ax.set_title('PC Bridge Gradient Alignment')
    ax.grid(axis='y', linewidth=0.6, alpha=0.35)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(axis='x', labelrotation=18)
    fig.tight_layout()
    out = args.out_dir / 'pc_bridge_gradient_alignment.png'
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f'Wrote {out}')

def diagnose_cartpole_mode_args(mode: str) -> tuple[str, ...]:
    if mode == 'pc':
        return ('--pc-gradient-mode', 'pc', '--device', 'cpu')
    if mode == 'pc_nudge_gated':
        return ('--pc-gradient-mode', 'pc_nudge_gated', '--pc-nudge-beta', '0.001', '--pc-infer', '300', '--max-infer-ticks', '300', '--no-adaptive-inference', '--device', 'cpu')
    if mode == 'pc_nudge_gated_fast':
        return ('--pc-gradient-mode', 'pc_nudge_gated_fast', '--device', 'cuda')
    raise ValueError(mode)

def diagnose_run_short_cartpole(args: argparse.Namespace) -> pd.DataFrame:
    rows = []
    script = diagnose_ROOT / '01_python_rtl' / 'run_cartpole_millidge.py'
    modes = ('pc', 'pc_nudge_gated', 'pc_nudge_gated_fast')
    for mode in modes:
        for seed in args.cartpole_seeds:
            out_csv = args.runs_dir / f'short_cartpole_{mode}_seed{seed}_{args.cartpole_episodes}.csv'
            if args.run_cartpole:
                cmd = [sys.executable, str(script), '--episodes', str(args.cartpole_episodes), '--seed', str(seed), '--value-backend', 'pc', '--policy-backend', 'bp', '--out-csv', str(out_csv), '--infotime', str(args.cartpole_episodes), *diagnose_cartpole_mode_args(mode)]
                print('Running short CartPole', mode, 'seed', seed)
                subprocess.run(cmd, check=True)
            if not out_csv.exists():
                continue
            data = pd.read_csv(out_csv)
            rewards = data['reward'].to_numpy(dtype=np.float64)
            rows.append({'mode': mode, 'seed': seed, 'episodes': len(rewards), 'avg_reward': float(np.mean(rewards)), 'final_avg50': float(np.mean(rewards[-50:])), 'best': int(np.max(rewards)), 'csv': str(out_csv)})
    df = pd.DataFrame(rows)
    if not df.empty:
        out = args.runs_dir / 'pc_bridge_short_cartpole.csv'
        df.to_csv(out, index=False, quoting=csv.QUOTE_MINIMAL)
        print(f'Wrote {out}')
        print(df.to_string(index=False))
    return df

def diagnose_parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs-dir', type=Path, default=diagnose_ROOT / 'python_runs')
    parser.add_argument('--out-dir', type=Path, default=diagnose_ROOT / 'figures')
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--hidden', type=int, default=16)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--query-ticks', type=int, default=300)
    parser.add_argument('--infer-ticks', type=int, default=300)
    parser.add_argument('--gamma-pc', type=float, default=0.1)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--nudge-beta', type=float, default=0.001)
    parser.add_argument('--state-scale', type=float, default=0.5)
    parser.add_argument('--target-scale', type=float, default=1.0)
    parser.add_argument('--run-cartpole', action='store_true')
    parser.add_argument('--cartpole-episodes', type=int, default=50)
    parser.add_argument('--cartpole-seeds', type=int, nargs='+', default=[42])
    return parser.parse_args()

def diagnose_main() -> None:
    args = diagnose_parse_args()
    df = diagnose_run_frozen_batch(args)
    diagnose_plot_alignment(args, df)
    diagnose_run_short_cartpole(args)

# Sweep Tick
# Source: 02_scripts/sweep_pc_tick_equivalence.py
# Sweep Torch tick-faithful critic settings on frozen batches.
sweep_tick_ROOT = Path(__file__).resolve().parents[1]
sweep_tick_TORCH_TICK_MODE = next((mode for mode in diagnose_MODES if mode.key == 'pc_nudge_gated_torch_tick'))
sweep_tick_TORCH_BACKVEC_MODE = next((mode for mode in diagnose_MODES if mode.key == 'pc_nudge_gated_torch_backvec'))

def sweep_tick_parse_float_list(text: str) -> list[float]:
    return [float(item) for item in text.split(',') if item]

def sweep_tick_parse_int_list(text: str) -> list[int]:
    return [int(item) for item in text.split(',') if item]

def sweep_tick_run_sweep(args: argparse.Namespace) -> pd.DataFrame:
    rng = np.random.default_rng(args.seed)
    states = (rng.standard_normal((args.batch_size, diagnose_STATE_SIZE)) * args.state_scale).astype(np.float64)
    targets = (rng.standard_normal((args.batch_size, diagnose_ACTION_SIZE)) * args.target_scale).astype(np.float64)
    rows = []
    for gamma_pc in args.gamma_pcs:
        for infer_ticks in args.infer_ticks:
            for query_ticks in args.query_ticks:
                for nudge_beta in args.nudge_betas:
                    local_args = argparse.Namespace(hidden=args.hidden, lr=args.lr, seed=args.seed, gamma_pc=gamma_pc, infer_ticks=infer_ticks, query_ticks=query_ticks, nudge_beta=nudge_beta)
                    mode = sweep_tick_TORCH_BACKVEC_MODE if args.backvec else sweep_tick_TORCH_TICK_MODE
                    reference_pc = diagnose_make_pc(mode, local_args)
                    bp = diagnose_copy_pc_to_bp(reference_pc, args.hidden)
                    bp_grads = diagnose_bp_batch_grads(bp, states, targets)
                    bp_flat = diagnose_flatten_grads(bp_grads)
                    pred = reference_pc.predict_np(states, target=False)
                    with torch.no_grad():
                        bp_forward = bp(torch.as_tensor(states, dtype=torch.float32)).cpu().numpy()
                    grads = diagnose_pc_batch_grads(reference_pc, states, targets)
                    grad_flat = diagnose_flatten_grads(grads)
                    optimal_scale = float(np.dot(bp_flat, grad_flat) / (np.dot(grad_flat, grad_flat) + 1e-12))
                    scaled = optimal_scale * grad_flat
                    rows.append({'gamma_pc': gamma_pc, 'infer_ticks': infer_ticks, 'query_ticks': query_ticks, 'nudge_beta': nudge_beta, 'grad_cosine_vs_bp': diagnose_cosine(bp_flat, grad_flat), 'grad_relerr_vs_bp': diagnose_relerr(bp_flat, grad_flat), 'grad_norm_ratio_vs_bp': float(np.linalg.norm(grad_flat) / (np.linalg.norm(bp_flat) + 1e-12)), 'optimal_grad_scale_vs_bp': optimal_scale, 'scaled_grad_relerr_vs_bp': diagnose_relerr(bp_flat, scaled), 'forward_mse_vs_bp': float(np.mean((pred - bp_forward) ** 2)), 'forward_max_abs_vs_bp': float(np.max(np.abs(pred - bp_forward)))})
                    print(rows[-1])
    df = pd.DataFrame(rows).sort_values(['scaled_grad_relerr_vs_bp', 'grad_cosine_vs_bp'], ascending=[True, False])
    args.runs_dir.mkdir(parents=True, exist_ok=True)
    out = args.runs_dir / args.out_name
    df.to_csv(out, index=False, quoting=csv.QUOTE_MINIMAL)
    print(f'Wrote {out}')
    print(df.head(args.top).to_string(index=False))
    return df

def sweep_tick_parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs-dir', type=Path, default=sweep_tick_ROOT / 'python_runs')
    parser.add_argument('--out-name', default='pc_tick_equivalence_sweep.csv')
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--hidden', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--state-scale', type=float, default=0.5)
    parser.add_argument('--target-scale', type=float, default=1.0)
    parser.add_argument('--gamma-pcs', type=sweep_tick_parse_float_list, default=sweep_tick_parse_float_list('0.02,0.05,0.1,0.2,0.4'))
    parser.add_argument('--infer-ticks', type=sweep_tick_parse_int_list, default=sweep_tick_parse_int_list('50,100,200,300,600'))
    parser.add_argument('--query-ticks', type=sweep_tick_parse_int_list, default=sweep_tick_parse_int_list('300'))
    parser.add_argument('--nudge-betas', type=sweep_tick_parse_float_list, default=sweep_tick_parse_float_list('0.0001,0.001,0.01'))
    parser.add_argument('--backvec', action='store_true')
    parser.add_argument('--top', type=int, default=12)
    return parser.parse_args()

def sweep_tick_main() -> None:
    sweep_tick_run_sweep(sweep_tick_parse_args())

COMMANDS = {
    'alignment': alignment_main,
    'diagnose': diagnose_main,
    'report': report_main,
    'sweep-tick': sweep_tick_main,
}

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a CartPole PC bridge report or diagnostic.",
        add_help=False,
    )
    parser.add_argument("command", choices=sorted(COMMANDS))
    if len(sys.argv) == 1 or sys.argv[1:] in (["-h"], ["--help"]):
        parser.print_help()
        return
    args, rest = parser.parse_known_args()
    old_argv = sys.argv[:]
    try:
        sys.argv = [old_argv[0], *rest]
        COMMANDS[args.command]()
    finally:
        sys.argv = old_argv


if __name__ == "__main__":
    main()
