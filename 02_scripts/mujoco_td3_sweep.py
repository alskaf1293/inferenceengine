#!/usr/bin/env python3
"""Consolidated MuJoCo TD3/AIF sweep reports."""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np


# Invertedpendulum
# Source: 02_scripts/exp_mujoco_pcpc_td3_multiseed.py
# Multi-seed TD3-AIF PC/PC InvertedPendulum reproduction sweep.
invertedpendulum_SEEDS = (1, 7, 21, 42, 84)
invertedpendulum_RUNS_DIR = Path('python_runs')
invertedpendulum_SCRIPT = Path('01_python_rtl/run_mujoco.py')

@dataclass(frozen=True)
class invertedpendulum_RunSpec:
    key: str
    label: str
    extra_args: tuple[str, ...]

    def csv_path(self, runs_dir: Path, seed: int, episodes: int) -> Path:
        return runs_dir / f'mujoco_td3aif_{self.key}_seed{seed}_{episodes}ep.csv'
invertedpendulum_CONFIGS: tuple[invertedpendulum_RunSpec, ...] = (invertedpendulum_RunSpec(key='bpbp', label='BP actor / BP critic (AIF)', extra_args=('--actor-backend', 'bp', '--critic-backend', 'bp', '--critic-semantics', 'aif')), invertedpendulum_RunSpec(key='pcpc', label='PC actor / PC critic (AIF exact-local 2-layer)', extra_args=('--actor-backend', 'pc', '--critic-backend', 'pc', '--critic-semantics', 'aif', '--pc-critic-value-scale', '100', '--pc-query', '100', '--critic-drift-every', '10')), invertedpendulum_RunSpec(key='pcpc_freeze950', label='PC actor / PC critic (AIF exact-local 2-layer + freeze@950)', extra_args=('--actor-backend', 'pc', '--critic-backend', 'pc', '--critic-semantics', 'aif', '--pc-critic-value-scale', '100', '--pc-query', '100', '--freeze-actor-after-eval', '950', '--critic-drift-every', '10')))

def invertedpendulum_run_missing(args: argparse.Namespace, configs: tuple[invertedpendulum_RunSpec, ...]) -> None:
    for spec in configs:
        for seed in args.seeds:
            out_csv = spec.csv_path(invertedpendulum_RUNS_DIR, seed, args.episodes)
            if out_csv.exists() and out_csv.stat().st_size > 0 and (not args.force):
                print(f'  skip existing: {out_csv}', flush=True)
                continue
            cmd = [sys.executable, str(invertedpendulum_SCRIPT), 'td3', '--env', args.env, '--episodes', str(args.episodes), '--seed', str(seed), '--start-steps', str(args.start_steps), '--update-after', str(args.update_after), '--batch-size', str(args.batch_size), '--lr-actor', str(args.lr_actor), '--lr-critic', str(args.lr_critic), '--eval-every', '10', '--eval-episodes', '5', '--final-eval-episodes', '10', '--device', args.device, '--out-csv', str(out_csv), '--infotime', str(args.infotime), *spec.extra_args]
            print(f'\nRunning: {spec.label} seed={seed} ...', flush=True)
            print('  ' + ' '.join(cmd), flush=True)
            subprocess.run(cmd, check=True)

def invertedpendulum_read_csv_metrics(path: Path) -> dict:
    """Extract metrics from a per-seed CSV."""
    rows = []
    with open(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    if not rows:
        return {}
    rewards = [float(r['reward']) for r in rows]
    evals = [float(r['eval_reward']) for r in rows if r.get('eval_reward', '') not in ('', None)]
    best_evals = [float(r['best_eval']) for r in rows if r.get('best_eval', '') not in ('', None)]
    cosines = [float(r['grad_cosine']) for r in rows if r.get('grad_cosine', '') not in ('', None)]
    final_avg10 = float(np.mean(rewards[-10:])) if rewards else float('nan')
    final_eval = evals[-1] if evals else float('nan')
    best_eval = best_evals[-1] if best_evals else float('nan')
    solved_train = sum((1 for r in rewards if r >= 999.0))
    min_cosine = float(np.min(cosines)) if cosines else float('nan')
    mean_cosine = float(np.mean(cosines)) if cosines else float('nan')
    final_cosine = cosines[-1] if cosines else float('nan')
    return {'final_avg10': final_avg10, 'final_eval': final_eval, 'best_eval': best_eval, 'solved_train_episodes': solved_train, 'best_eval_solved': best_eval >= 999.0, 'final_eval_solved': final_eval >= 999.0, 'min_grad_cosine': min_cosine, 'mean_grad_cosine': mean_cosine, 'final_grad_cosine': final_cosine}

def invertedpendulum_summarize(args: argparse.Namespace, configs: tuple[invertedpendulum_RunSpec, ...]) -> None:
    summary_path = invertedpendulum_RUNS_DIR / f'mujoco_td3aif_multiseed_summary_{args.episodes}ep.csv'
    aggregate_path = invertedpendulum_RUNS_DIR / f'mujoco_td3aif_multiseed_aggregate_{args.episodes}ep.csv'
    summary_rows = []
    for spec in configs:
        for seed in args.seeds:
            csv_path = spec.csv_path(invertedpendulum_RUNS_DIR, seed, args.episodes)
            if not csv_path.exists():
                print(f'  missing: {csv_path}')
                continue
            m = invertedpendulum_read_csv_metrics(csv_path)
            summary_rows.append({'config': spec.key, 'label': spec.label, 'seed': seed, 'csv': str(csv_path), **m})
    with open(summary_path, 'w', newline='') as f:
        if summary_rows:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)
    print(f'\nSummary: {summary_path}')
    agg_rows = []
    for spec in configs:
        rows = [r for r in summary_rows if r['config'] == spec.key]
        if not rows:
            continue
        final_avg10s = [r['final_avg10'] for r in rows if not np.isnan(r['final_avg10'])]
        final_evals = [r['final_eval'] for r in rows if not np.isnan(r['final_eval'])]
        best_evals = [r['best_eval'] for r in rows if not np.isnan(r['best_eval'])]
        solved_train_total = sum((r['solved_train_episodes'] for r in rows))
        best_eval_solved_rate = sum((1 for r in rows if r['best_eval_solved'])) / len(rows)
        final_eval_solved_rate = sum((1 for r in rows if r['final_eval_solved'])) / len(rows)
        agg_rows.append({'config': spec.key, 'label': spec.label, 'n_seeds': len(rows), 'mean_final_avg10': float(np.mean(final_avg10s)) if final_avg10s else float('nan'), 'std_final_avg10': float(np.std(final_avg10s)) if final_avg10s else float('nan'), 'mean_final_eval': float(np.mean(final_evals)) if final_evals else float('nan'), 'mean_best_eval': float(np.mean(best_evals)) if best_evals else float('nan'), 'solved_train_total': solved_train_total, 'best_eval_solved_rate': best_eval_solved_rate, 'final_eval_solved_rate': final_eval_solved_rate})
        print(f'\n{spec.label} ({len(rows)} seeds):')
        print(f"  mean final avg10  = {agg_rows[-1]['mean_final_avg10']:.2f}")
        print(f"  mean final eval   = {agg_rows[-1]['mean_final_eval']:.2f}")
        print(f"  mean best eval    = {agg_rows[-1]['mean_best_eval']:.2f}")
        print(f"  best-eval solved  = {sum((1 for r in rows if r['best_eval_solved']))}/{len(rows)}")
        print(f"  final-eval solved = {sum((1 for r in rows if r['final_eval_solved']))}/{len(rows)}")
    with open(aggregate_path, 'w', newline='') as f:
        if agg_rows:
            writer = csv.DictWriter(f, fieldnames=list(agg_rows[0].keys()))
            writer.writeheader()
            writer.writerows(agg_rows)
    print(f'\nAggregate: {aggregate_path}')

def invertedpendulum_main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--env', default='InvertedPendulum-v5')
    parser.add_argument('--episodes', type=int, default=600)
    parser.add_argument('--seeds', type=int, nargs='+', default=list(invertedpendulum_SEEDS))
    parser.add_argument('--configs', nargs='+', default=None, help='Subset of config keys to run (default: all)')
    parser.add_argument('--start-steps', type=int, default=1000)
    parser.add_argument('--update-after', type=int, default=1000)
    parser.add_argument('--batch-size', type=int, default=100)
    parser.add_argument('--lr-actor', type=float, default=0.0003)
    parser.add_argument('--lr-critic', type=float, default=0.0003)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--run-missing', action='store_true')
    parser.add_argument('--force', action='store_true', help='Re-run even if CSV exists')
    parser.add_argument('--infotime', type=int, default=50)
    args = parser.parse_args()
    selected = tuple((c for c in invertedpendulum_CONFIGS if args.configs is None or c.key in args.configs))
    if not selected:
        print('No matching configs. Available:', [c.key for c in invertedpendulum_CONFIGS])
        sys.exit(1)
    invertedpendulum_RUNS_DIR.mkdir(exist_ok=True)
    if args.run_missing:
        invertedpendulum_run_missing(args, selected)
    invertedpendulum_summarize(args, selected)

# Reacher
# Source: 02_scripts/exp_reacher_pcpc_aif_td3.py
# Reacher TD3 -> BP-AIF -> PC/PC AIF replication sweep.
reacher_SEEDS = (1, 7, 21, 42, 84)
reacher_RUNS_DIR = Path('python_runs')
reacher_SCRIPT = Path('01_python_rtl/run_mujoco.py')

@dataclass(frozen=True)
class reacher_RunSpec:
    key: str
    label: str
    extra_args: tuple[str, ...]

    def csv_path(self, runs_dir: Path, seed: int, timesteps: int) -> Path:
        return runs_dir / f'reacher_td3_{self.key}_seed{seed}_{timesteps}.csv'
reacher_CONFIGS: tuple[reacher_RunSpec, ...] = (reacher_RunSpec(key='bp_q', label='BP actor / BP critic (TD3 Q)', extra_args=('--actor-backend', 'bp', '--critic-backend', 'bp', '--critic-semantics', 'q')), reacher_RunSpec(key='bp_aif', label='BP actor / BP critic (AIF, G=-Q)', extra_args=('--actor-backend', 'bp', '--critic-backend', 'bp', '--critic-semantics', 'aif')), reacher_RunSpec(key='pcpc_aif_bpequiv', label='PC actor / PC critic (AIF, BP-equivalent PC update)', extra_args=('--actor-backend', 'pc', '--critic-backend', 'pc', '--critic-semantics', 'aif', '--pc-critic-gradient-mode', 'bp_equiv', '--pc-critic-value-scale', '1')))

def reacher_selected_configs(keys: list[str] | None) -> tuple[reacher_RunSpec, ...]:
    configs = tuple((c for c in reacher_CONFIGS if keys is None or c.key in keys))
    if not configs:
        raise SystemExit(f'No matching configs. Available: {[c.key for c in reacher_CONFIGS]}')
    return configs

def reacher_run_missing(args: argparse.Namespace, configs: tuple[reacher_RunSpec, ...]) -> None:
    reacher_RUNS_DIR.mkdir(exist_ok=True)
    for spec in configs:
        for seed in args.seeds:
            out_csv = spec.csv_path(reacher_RUNS_DIR, seed, args.total_timesteps)
            if out_csv.exists() and out_csv.stat().st_size > 0 and (not args.force):
                print(f'skip existing: {out_csv}', flush=True)
                continue
            cmd = [sys.executable, str(reacher_SCRIPT), 'td3', '--env', args.env, '--total-timesteps', str(args.total_timesteps), '--seed', str(seed), '--start-steps', str(args.start_steps), '--update-after', str(args.update_after), '--batch-size', str(args.batch_size), '--lr-actor', str(args.lr_actor), '--lr-critic', str(args.lr_critic), '--exploration-noise', str(args.exploration_noise), '--policy-noise', str(args.policy_noise), '--noise-clip', str(args.noise_clip), '--eval-every', '0', '--eval-every-steps', str(args.eval_every_steps), '--eval-episodes', str(args.eval_episodes), '--final-eval-episodes', str(args.final_eval_episodes), '--infotime', str(args.infotime), '--device', args.device, '--out-csv', str(out_csv), *spec.extra_args]
            if args.print_device:
                cmd.append('--print-device')
            print(f'\nRunning {spec.key} seed={seed}', flush=True)
            print(' '.join(cmd), flush=True)
            subprocess.run(cmd, check=True)

def reacher_read_csv_metrics(path: Path) -> dict[str, float | int | str]:
    rows = []
    with open(path) as f:
        reader = csv.DictReader(f)
        rows.extend(reader)
    if not rows:
        return {}
    rewards = [float(r['reward']) for r in rows]
    evals = [float(r['eval_reward']) for r in rows if r.get('eval_reward')]
    best_evals = [float(r['best_eval']) for r in rows if r.get('best_eval')]
    final_avg10 = float(np.mean(rewards[-10:])) if rewards else float('nan')
    final_avg50 = float(np.mean(rewards[-50:])) if rewards else float('nan')
    return {'episodes': len(rows), 'final_avg10': final_avg10, 'final_avg50': final_avg50, 'best_train_reward': float(np.max(rewards)) if rewards else float('nan'), 'final_eval': evals[-1] if evals else float('nan'), 'best_eval': best_evals[-1] if best_evals else float('nan')}

def reacher_summarize(args: argparse.Namespace, configs: tuple[reacher_RunSpec, ...]) -> None:
    reacher_RUNS_DIR.mkdir(exist_ok=True)
    summary_path = reacher_RUNS_DIR / f'reacher_td3_pcpc_summary_{args.total_timesteps}.csv'
    aggregate_path = reacher_RUNS_DIR / f'reacher_td3_pcpc_aggregate_{args.total_timesteps}.csv'
    summary_rows = []
    for spec in configs:
        for seed in args.seeds:
            csv_path = spec.csv_path(reacher_RUNS_DIR, seed, args.total_timesteps)
            if not csv_path.exists():
                print(f'missing: {csv_path}', flush=True)
                continue
            metrics = reacher_read_csv_metrics(csv_path)
            summary_rows.append({'config': spec.key, 'label': spec.label, 'seed': seed, 'csv': str(csv_path), **metrics})
    if summary_rows:
        with open(summary_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)
    print(f'\nSummary: {summary_path}')
    aggregate_rows = []
    for spec in configs:
        rows = [r for r in summary_rows if r['config'] == spec.key]
        if not rows:
            continue
        final_evals = [r['final_eval'] for r in rows if not np.isnan(r['final_eval'])]
        best_evals = [r['best_eval'] for r in rows if not np.isnan(r['best_eval'])]
        final_avg50s = [r['final_avg50'] for r in rows if not np.isnan(r['final_avg50'])]
        aggregate_rows.append({'config': spec.key, 'label': spec.label, 'n_seeds': len(rows), 'mean_final_avg50': float(np.mean(final_avg50s)) if final_avg50s else float('nan'), 'mean_final_eval': float(np.mean(final_evals)) if final_evals else float('nan'), 'mean_best_eval': float(np.mean(best_evals)) if best_evals else float('nan'), 'std_final_eval': float(np.std(final_evals)) if final_evals else float('nan')})
        print(f'\n{spec.label}:')
        print(f"  mean final avg50 = {aggregate_rows[-1]['mean_final_avg50']:.3f}")
        print(f"  mean final eval  = {aggregate_rows[-1]['mean_final_eval']:.3f}")
        print(f"  mean best eval   = {aggregate_rows[-1]['mean_best_eval']:.3f}")
    if aggregate_rows:
        with open(aggregate_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(aggregate_rows[0].keys()))
            writer.writeheader()
            writer.writerows(aggregate_rows)
    print(f'\nAggregate: {aggregate_path}')

def reacher_parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--env', default='Reacher-v5')
    parser.add_argument('--total-timesteps', type=int, default=100000)
    parser.add_argument('--seeds', type=int, nargs='+', default=list(reacher_SEEDS))
    parser.add_argument('--configs', nargs='+', default=None, help='Subset of: bp_q bp_aif pcpc_aif_bpequiv')
    parser.add_argument('--start-steps', type=int, default=1000)
    parser.add_argument('--update-after', type=int, default=1000)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--lr-actor', type=float, default=0.0003)
    parser.add_argument('--lr-critic', type=float, default=0.0003)
    parser.add_argument('--exploration-noise', type=float, default=0.1)
    parser.add_argument('--policy-noise', type=float, default=0.2)
    parser.add_argument('--noise-clip', type=float, default=0.5)
    parser.add_argument('--eval-every-steps', type=int, default=5000)
    parser.add_argument('--eval-episodes', type=int, default=5)
    parser.add_argument('--final-eval-episodes', type=int, default=10)
    parser.add_argument('--infotime', type=int, default=100)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='cuda')
    parser.add_argument('--run-missing', action='store_true')
    parser.add_argument('--force', action='store_true')
    parser.add_argument('--print-device', action='store_true')
    return parser.parse_args()

def reacher_main() -> None:
    args = reacher_parse_args()
    configs = reacher_selected_configs(args.configs)
    if args.run_missing:
        reacher_run_missing(args, configs)
    reacher_summarize(args, configs)

# Halfcheetah
# Source: 02_scripts/exp_halfcheetah_pcpc_aif_td3.py
# HalfCheetah TD3 -> BP-AIF -> PC/PC AIF replication sweep.
halfcheetah_SEEDS = (1, 7, 21, 42, 84)
halfcheetah_RUNS_DIR = Path('python_runs')
halfcheetah_SCRIPT = Path('01_python_rtl/run_mujoco.py')

@dataclass(frozen=True)
class halfcheetah_RunSpec:
    key: str
    label: str
    extra_args: tuple[str, ...]

    def csv_path(self, runs_dir: Path, seed: int, timesteps: int) -> Path:
        return runs_dir / f'halfcheetah_td3_{self.key}_seed{seed}_{timesteps}.csv'
halfcheetah_CONFIGS: tuple[halfcheetah_RunSpec, ...] = (halfcheetah_RunSpec(key='bp_q', label='BP actor / BP critic (TD3 Q)', extra_args=('--actor-backend', 'bp', '--critic-backend', 'bp', '--critic-semantics', 'q')), halfcheetah_RunSpec(key='bp_aif', label='BP actor / BP critic (AIF, G=-Q)', extra_args=('--actor-backend', 'bp', '--critic-backend', 'bp', '--critic-semantics', 'aif')), halfcheetah_RunSpec(key='pcpc_aif_bpequiv', label='PC actor / PC critic (AIF, BP-equivalent PC update)', extra_args=('--actor-backend', 'pc', '--critic-backend', 'pc', '--critic-semantics', 'aif', '--pc-critic-gradient-mode', 'bp_equiv', '--pc-critic-value-scale', '1')))

def halfcheetah_selected_configs(keys: list[str] | None) -> tuple[halfcheetah_RunSpec, ...]:
    configs = tuple((c for c in halfcheetah_CONFIGS if keys is None or c.key in keys))
    if not configs:
        raise SystemExit(f'No matching configs. Available: {[c.key for c in halfcheetah_CONFIGS]}')
    return configs

def halfcheetah_run_missing(args: argparse.Namespace, configs: tuple[halfcheetah_RunSpec, ...]) -> None:
    halfcheetah_RUNS_DIR.mkdir(exist_ok=True)
    for spec in configs:
        for seed in args.seeds:
            out_csv = spec.csv_path(halfcheetah_RUNS_DIR, seed, args.total_timesteps)
            if out_csv.exists() and out_csv.stat().st_size > 0 and (not args.force):
                print(f'skip existing: {out_csv}', flush=True)
                continue
            cmd = [sys.executable, str(halfcheetah_SCRIPT), 'td3', '--env', args.env, '--total-timesteps', str(args.total_timesteps), '--seed', str(seed), '--hidden', str(args.hidden), '--start-steps', str(args.start_steps), '--update-after', str(args.update_after), '--batch-size', str(args.batch_size), '--lr-actor', str(args.lr_actor), '--lr-critic', str(args.lr_critic), '--exploration-noise', str(args.exploration_noise), '--policy-noise', str(args.policy_noise), '--noise-clip', str(args.noise_clip), '--eval-every', '0', '--eval-every-steps', str(args.eval_every_steps), '--eval-episodes', str(args.eval_episodes), '--final-eval-episodes', str(args.final_eval_episodes), '--infotime', str(args.infotime), '--device', args.device, '--out-csv', str(out_csv), *spec.extra_args]
            if args.print_device:
                cmd.append('--print-device')
            print(f'\nRunning {spec.key} seed={seed}', flush=True)
            print(' '.join(cmd), flush=True)
            subprocess.run(cmd, check=True)

def halfcheetah_read_csv_metrics(path: Path) -> dict[str, float | int | str]:
    rows = []
    with open(path) as f:
        reader = csv.DictReader(f)
        rows.extend(reader)
    if not rows:
        return {}
    rewards = [float(r['reward']) for r in rows]
    evals = [float(r['eval_reward']) for r in rows if r.get('eval_reward')]
    best_evals = [float(r['best_eval']) for r in rows if r.get('best_eval')]
    return {'episodes': len(rows), 'final_avg10': float(np.mean(rewards[-10:])) if rewards else float('nan'), 'final_avg50': float(np.mean(rewards[-50:])) if rewards else float('nan'), 'best_train_reward': float(np.max(rewards)) if rewards else float('nan'), 'final_eval': evals[-1] if evals else float('nan'), 'best_eval': best_evals[-1] if best_evals else float('nan')}

def halfcheetah_summarize(args: argparse.Namespace, configs: tuple[halfcheetah_RunSpec, ...]) -> None:
    halfcheetah_RUNS_DIR.mkdir(exist_ok=True)
    summary_path = halfcheetah_RUNS_DIR / f'halfcheetah_td3_pcpc_summary_{args.total_timesteps}.csv'
    aggregate_path = halfcheetah_RUNS_DIR / f'halfcheetah_td3_pcpc_aggregate_{args.total_timesteps}.csv'
    summary_rows = []
    for spec in configs:
        for seed in args.seeds:
            csv_path = spec.csv_path(halfcheetah_RUNS_DIR, seed, args.total_timesteps)
            if not csv_path.exists():
                print(f'missing: {csv_path}', flush=True)
                continue
            summary_rows.append({'config': spec.key, 'label': spec.label, 'seed': seed, 'csv': str(csv_path), **halfcheetah_read_csv_metrics(csv_path)})
    if summary_rows:
        with open(summary_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)
    print(f'\nSummary: {summary_path}')
    aggregate_rows = []
    for spec in configs:
        rows = [r for r in summary_rows if r['config'] == spec.key]
        if not rows:
            continue
        final_evals = [r['final_eval'] for r in rows if not np.isnan(r['final_eval'])]
        best_evals = [r['best_eval'] for r in rows if not np.isnan(r['best_eval'])]
        final_avg50s = [r['final_avg50'] for r in rows if not np.isnan(r['final_avg50'])]
        aggregate_rows.append({'config': spec.key, 'label': spec.label, 'n_seeds': len(rows), 'mean_final_avg50': float(np.mean(final_avg50s)) if final_avg50s else float('nan'), 'mean_final_eval': float(np.mean(final_evals)) if final_evals else float('nan'), 'mean_best_eval': float(np.mean(best_evals)) if best_evals else float('nan'), 'std_final_eval': float(np.std(final_evals)) if final_evals else float('nan')})
        print(f'\n{spec.label}:')
        print(f"  mean final avg50 = {aggregate_rows[-1]['mean_final_avg50']:.3f}")
        print(f"  mean final eval  = {aggregate_rows[-1]['mean_final_eval']:.3f}")
        print(f"  mean best eval   = {aggregate_rows[-1]['mean_best_eval']:.3f}")
    if aggregate_rows:
        with open(aggregate_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(aggregate_rows[0].keys()))
            writer.writeheader()
            writer.writerows(aggregate_rows)
    print(f'\nAggregate: {aggregate_path}')

def halfcheetah_parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--env', default='HalfCheetah-v5')
    parser.add_argument('--total-timesteps', type=int, default=300000)
    parser.add_argument('--seeds', type=int, nargs='+', default=list(halfcheetah_SEEDS))
    parser.add_argument('--configs', nargs='+', default=None, help='Subset of: bp_q bp_aif pcpc_aif_bpequiv')
    parser.add_argument('--hidden', type=int, default=256)
    parser.add_argument('--start-steps', type=int, default=10000)
    parser.add_argument('--update-after', type=int, default=10000)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--lr-actor', type=float, default=0.0003)
    parser.add_argument('--lr-critic', type=float, default=0.0003)
    parser.add_argument('--exploration-noise', type=float, default=0.1)
    parser.add_argument('--policy-noise', type=float, default=0.2)
    parser.add_argument('--noise-clip', type=float, default=0.5)
    parser.add_argument('--eval-every-steps', type=int, default=10000)
    parser.add_argument('--eval-episodes', type=int, default=5)
    parser.add_argument('--final-eval-episodes', type=int, default=10)
    parser.add_argument('--infotime', type=int, default=10)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='cuda')
    parser.add_argument('--run-missing', action='store_true')
    parser.add_argument('--force', action='store_true')
    parser.add_argument('--print-device', action='store_true')
    return parser.parse_args()

def halfcheetah_main() -> None:
    args = halfcheetah_parse_args()
    configs = halfcheetah_selected_configs(args.configs)
    if args.run_missing:
        halfcheetah_run_missing(args, configs)
    halfcheetah_summarize(args, configs)

ENV_COMMANDS = {
    'halfcheetah': halfcheetah_main,
    'halfcheetah-v5': halfcheetah_main,
    'invertedpendulum': invertedpendulum_main,
    'invertedpendulum-v5': invertedpendulum_main,
    'reacher': reacher_main,
    'reacher-v5': reacher_main,
}

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a MuJoCo TD3/AIF sweep; remaining args are passed through.",
        add_help=False,
    )
    parser.add_argument("--env", required=True)
    if len(sys.argv) == 1 or sys.argv[1:] in (["-h"], ["--help"]):
        parser.print_help()
        return
    args, rest = parser.parse_known_args()
    key = args.env.lower()
    command = ENV_COMMANDS.get(key)
    if command is None:
        known = ", ".join(sorted(ENV_COMMANDS))
        raise SystemExit(f"unknown env {args.env!r}; known envs: {known}")
    old_argv = sys.argv[:]
    try:
        sys.argv = [old_argv[0], "--env", args.env, *rest]
        command()
    finally:
        sys.argv = old_argv


if __name__ == "__main__":
    main()
