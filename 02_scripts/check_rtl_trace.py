#!/usr/bin/env python3
"""Current RTL trace checkers for the Algorithm-1 active-inference path.

Older substrate/research checkers were split to
02_scripts/legacy/check_rtl_trace_legacy.py so this file stays focused on the current
CartPole Algorithm-1 RTL proof surface.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "01_python_rtl")
from online_pc_engine import OnlinePCEngine, OnlinePCOp

def read_csv_rows(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open(newline='') as f:
        return list(csv.DictReader(f))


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

"""
meta = {
    "format": "cartpole_online_ops_v1",
    "state_size": 4,
    "action_size": 2,
    "hidden": 4,
    "discount": 0.99,

    "aif_target_mode": "algorithm1",
    "aif_epistemic_scale": 0.01,
    "aif_ambiguity_scale": 0.01,

    "value_scale": 1.0,
    "continuous_state": True,

    "has_transition": True,
    "has_encoder": True,
    "has_decoder": True,

    "ops": [
        {...},
        {...},
        ...
    ],

    "aif_terms": [
        {...},
        {...},
        ...
    ],
}
"""
"""
an individual op block looks like 

{
    "op_index": 0,
    "episode": 1,
    "step": 1,
    "kernel": "encoder",
    "name": "cartpole_encoder_query_current",
    "ticks": 2,
    "alpha": 0.0,
    "gamma": 0.1,
    "top": [
        -0.040582265704870224,
        0.04756223410367966,
        0.026113970205187798,
        0.02860642969608307
    ],
    "bottom": None,
    "clamp_top": True,
    "clamp_bottom": False,
    "reset_state": False,
    "output": [
        0.0009021645661978045,
        0.00108144527410185,
        0.0007239169356985957,
        0.0010653075407594517
    ]
}
"""

# Given a Python artifact and an RTL-generated CSV trace, prove that the RTL environment loop
# executed the same Algorithm-1 CartPole operation sequence that Python expected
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


    """
    terms_by_step = {
        (0, 0): {
            "reward_term": 1.0,
            "epistemic_term": 0.03,
            "ambiguity_term": 0.01,
            "done": False,
        },
        (0, 1): {
            "reward_term": 1.0,
            "epistemic_term": 0.02,
            "ambiguity_term": 0.015,
            "done": False,
        },
    }
    """
    """
    ops_by_key = {
        (0, 3, "cartpole_policy_query_next"): {
            "op_index": 42,
            "episode": 0,
            "step": 3,
            "kernel": "policy",
            "name": "cartpole_policy_query_next",
            "output": [0.35, 0.65],
        },

        (0, 3, "cartpole_value_query_next"): {
            "op_index": 43,
            "episode": 0,
            "step": 3,
            "kernel": "value",
            "name": "cartpole_value_query_next",
            "output": [1.2, 0.8],
        },
    }
    """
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


"""
cartpole_online_env_loop_rtl_main() checks whether the machine follows the recipe in the right order.
cartpole_online_learning_audit_rtl_main() checks whether the ingredients actually changed after cooking.
"""

def cartpole_online_learning_audit_rtl_main() -> None:
    # parse arguments
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', required=True)
    parser.add_argument('--expected', required=True)
    parser.add_argument('--audit', required=True)
    parser.add_argument('--tol', type=float, default=2e-03)
    parser.add_argument('--min-delta', type=float, default=1e-07)
    args = parser.parse_args()

    """
        [
            {
                "op_index": "0",
                "kernel": "encoder",
                "name": "cartpole_encoder_current",
                "out_0": "0.12",
                "out_1": "-0.03",
                "out_2": "0.44",
                "out_3": "0.01",
            },
            {
                "op_index": "1",
                "kernel": "policy",
                "name": "cartpole_policy_query",
                "out_0": "0.40",
                "out_1": "0.60",
                "out_2": "0.0",
                "out_3": "0.0",
            },
        ]

        becomes got_rows:

        {
            0: {"op_index": "0", "kernel": "encoder", ...},
            1: {"op_index": "1", "kernel": "policy", ...},
        }

        expected_rows is the python trace
    """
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


def read_two_lane_rows(path: str | Path) -> dict[int, tuple[float, float]]:
    with Path(path).open(newline='', encoding='utf-8') as handle:
        rows = {}
        for row in csv.DictReader(handle):
            rows[int(row['op_index'])] = (float(row['out_0']), float(row['out_1']))
        return rows


def cartpole_chip_trace_main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--actual', type=Path, default=Path('runs/cartpole_online_ops/value_ops_chip.csv'))
    parser.add_argument('--expected', type=Path, default=Path('runs/cartpole_online_ops/value_ops_rtl.csv'))
    parser.add_argument('--json-out', type=Path, default=Path('runs/cartpole_online_ops/value_ops_chip_compare.json'))
    parser.add_argument('--md-out', type=Path, default=Path('runs/cartpole_online_ops/value_ops_chip_compare.md'))
    parser.add_argument('--tolerance', type=float, default=1e-6)
    args = parser.parse_args()

    actual = read_two_lane_rows(args.actual)
    expected = read_two_lane_rows(args.expected)
    mismatches = []
    max_abs_error = 0.0
    for op_index in sorted(set(actual) | set(expected)):
        if op_index not in actual or op_index not in expected:
            mismatches.append({'op_index': op_index, 'reason': 'missing row'})
            continue
        for lane, (a_val, e_val) in enumerate(zip(actual[op_index], expected[op_index])):
            err = abs(a_val - e_val)
            max_abs_error = max(max_abs_error, err)
            if err > args.tolerance:
                mismatches.append({
                    'op_index': op_index,
                    'lane': lane,
                    'actual': a_val,
                    'expected': e_val,
                    'abs_error': err,
                })

    report = {
        'actual': str(args.actual),
        'expected': str(args.expected),
        'rows_actual': len(actual),
        'rows_expected': len(expected),
        'tolerance': args.tolerance,
        'max_abs_error': max_abs_error,
        'mismatch_count': len(mismatches),
        'status': 'pass' if not mismatches else 'fail',
        'mismatches': mismatches[:20],
    }
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')

    lines = [
        '# CartPole Chip Wrapper Trace Compare',
        '',
        f'- Actual: `{args.actual}`',
        f'- Expected: `{args.expected}`',
        f'- Rows actual/expected: `{len(actual)} / {len(expected)}`',
        f'- Max absolute error: `{max_abs_error:.9g}`',
        f'- Tolerance: `{args.tolerance:.9g}`',
        f"- Status: `{report['status']}`",
    ]
    if mismatches:
        lines.extend(['', 'First mismatches:', ''])
        for item in mismatches[:10]:
            lines.append(f'- `{item}`')
    args.md_out.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(args.md_out)
    print(args.json_out)
    print(f"status {report['status']} max_abs_error {max_abs_error:.9g}")
    if mismatches:
        raise SystemExit(1)
    print('PASS CartPole chip wrapper trace matches expected two-lane value trace')

CHECKS = {
    "cartpole-aif-scalar-rtl": cartpole_aif_scalar_rtl_main,
    "cartpole-aif-terms": cartpole_aif_terms_main,
    "cartpole-chip-trace": cartpole_chip_trace_main,
    "cartpole-machine-trace": cartpole_machine_trace_main,
    "cartpole-online-env-loop-rtl": cartpole_online_env_loop_rtl_main,
    "cartpole-online-learning-audit-rtl": cartpole_online_learning_audit_rtl_main,
    "cartpole-online-mixed-top-rtl": cartpole_online_mixed_top_rtl_main,
    "cartpole-online-ops": cartpole_online_ops_main,
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run one current Algorithm-1 RTL trace checker; remaining args are passed through.",
        add_help=False,
    )
    parser.add_argument("--kind", required=True, choices=sorted(CHECKS))
    if len(sys.argv) == 1 or sys.argv[1:] in (["-h"], ["--help"]):
        parser.print_help()
        print("\nLegacy checkers live in 02_scripts/legacy/check_rtl_trace_legacy.py.")
        return
    args, rest = parser.parse_known_args()
    old_argv = sys.argv[:]
    try:
        sys.argv = [old_argv[0], *rest]
        CHECKS[args.kind]()
    finally:
        sys.argv = old_argv


if __name__ == "__main__":
    main()
