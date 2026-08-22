from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from online_pc_engine import OnlinePCOp
from pc_network import PCNet3Layer

if TYPE_CHECKING:
    from cartpole_pc_models import PCObservationModel, PCPolicyModel, PCTransitionModel, PCValueModel


ACTION_SIZE = 2
STATE_SIZE = 4


def as_float_list(values: np.ndarray) -> list[float]:
    return [float(v) for v in np.asarray(values, dtype=np.float64).reshape(-1)]


class AIFStepTerms:
    """Named scalar terms used to clamp the G_psi / value PC network."""

    reward_term: float
    epistemic_term: float
    ambiguity_term: float
    bootstrapped_efe: float
    efe_target: float
    transition_error: float
    decoder_recon_error: float

    def as_dict(self) -> dict[str, float]:
        return {
            'reward_term': self.reward_term,
            'epistemic_term': self.epistemic_term,
            'ambiguity_term': self.ambiguity_term,
            'bootstrapped_efe': self.bootstrapped_efe,
            'efe_target': self.efe_target,
            'transition_error': self.transition_error,
            'decoder_recon_error': self.decoder_recon_error,
        }

def mse_np(a: np.ndarray, b: np.ndarray) -> float:
    delta = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    return float(np.mean(delta ** 2))


def centered_window(length: int, center_num: int, center_den: int, count: int) -> range:
    if length <= 0 or count <= 0:
        return range(0, 0)
    if count >= length:
        return range(0, length)
    center = int(round(center_num / max(center_den, 1)))
    start = center - (count // 2)
    start = max(0, min(start, length - count))
    return range(start, start + count)


def adjacent_weight_mask(lower_width: int, upper_width: int, lower_to_upper: int, upper_to_lower: int) -> np.ndarray:
    mask = np.zeros((lower_width, upper_width), dtype=np.float64)
    for lower_idx in range(lower_width):
        center_num = lower_idx * max(upper_width - 1, 0)
        center_den = max(lower_width - 1, 1)
        for upper_idx in centered_window(upper_width, center_num, center_den, lower_to_upper):
            mask[lower_idx, upper_idx] = 1.0
    for upper_idx in range(upper_width):
        center_num = upper_idx * max(lower_width - 1, 0)
        center_den = max(upper_width - 1, 1)
        for lower_idx in centered_window(lower_width, center_num, center_den, upper_to_lower):
            mask[lower_idx, upper_idx] = 1.0
    return mask

def build_aif_step_terms(
    *,
    reward: float,
    done: bool,
    transition_error: float,
    decoder_recon_error: float,
    next_probs: np.ndarray,
    next_values: np.ndarray,
    args: argparse.Namespace,
) -> AIFStepTerms:
    """Build the Algorithm-1-shaped bootstrapped G target.

    The current code still uses a utility-style G_psi proxy where larger values
    drive preferred actions. In `legacy` mode this reproduces the existing
    reward + epistemic + bootstrap target. In `algorithm1` mode the decoder
    reconstruction error is exposed as an ambiguity penalty term.
    """

    reward_term = float(reward)
    epistemic_term = float(args.aif_epistemic_scale * transition_error)
    ambiguity_term = float(args.aif_ambiguity_scale * decoder_recon_error)
    bootstrapped_efe = 0.0 if done else float(np.dot(next_probs, next_values))
    if args.aif_target_mode == 'legacy':
        efe_target = reward_term + epistemic_term + args.discount * bootstrapped_efe
    elif args.aif_target_mode == 'algorithm1':
        efe_target = reward_term + epistemic_term - ambiguity_term + args.discount * bootstrapped_efe
    else:
        raise ValueError(f"Unknown AIF target mode '{args.aif_target_mode}'")
    return AIFStepTerms(
        reward_term=reward_term,
        epistemic_term=epistemic_term,
        ambiguity_term=ambiguity_term,
        bootstrapped_efe=bootstrapped_efe,
        efe_target=float(efe_target),
        transition_error=float(transition_error),
        decoder_recon_error=float(decoder_recon_error),
    )

class CartPoleOnlineTrace:
    """Frozen operation stream emitted by the online CartPole loop."""

    def __init__(
        self,
        args: argparse.Namespace,
        value_model: PCValueModel,
        policy_model: PCPolicyModel,
        transition_model: PCTransitionModel | None = None,
        encoder_model: PCObservationModel | None = None,
        decoder_model: PCObservationModel | None = None,
    ):
        self.args = args
        self.value_model = value_model
        self.policy_model = policy_model
        self.transition_model = transition_model
        self.encoder_model = encoder_model
        self.decoder_model = decoder_model
        self.continuous_state = bool(args.continuous_pc_state)
        self.ops: list[dict[str, object]] = []
        self.value_initial = self._weights(value_model.net)
        self.policy_initial = self._weights(policy_model.net)
        self.transition_initial = None if transition_model is None else self._weights(transition_model.net)
        self.encoder_initial = None if encoder_model is None else self._weights(encoder_model.net)
        self.decoder_initial = None if decoder_model is None else self._weights(decoder_model.net)
        self.value_engine = value_model._value_online_engine(target=False, alpha=0.0) if self.continuous_state else None
        self.policy_engine = policy_model._policy_online_engine(alpha=0.0) if self.continuous_state else None
        self.transition_engine = transition_model._online_engine(alpha=0.0) if (self.continuous_state and transition_model is not None) else None
        self.encoder_engine = encoder_model._online_engine(alpha=0.0) if (self.continuous_state and encoder_model is not None) else None
        self.decoder_engine = decoder_model._online_engine(alpha=0.0) if (self.continuous_state and decoder_model is not None) else None
        self._last_episode_by_kernel: dict[str, int] = {}
        self.aif_terms: list[dict[str, object]] = []
        self.machine_steps: list[dict[str, object]] = []

    @staticmethod
    def _weights(net: PCNet3Layer) -> dict[str, np.ndarray]:
        return {
            'W0': net.layer0.W.copy(),
            'b0': net.layer0.bias.copy(),
            'W1': net.layer1.W.copy(),
            'b1': net.layer1.bias.copy(),
        }

    @staticmethod
    def _array_checksum(value: np.ndarray) -> str:
        arr = np.asarray(value, dtype=np.float32)
        return hashlib.sha256(arr.tobytes()).hexdigest()[:16]

    @classmethod
    def _weight_checksums(cls, weights: dict[str, np.ndarray]) -> dict[str, object]:
        pieces = {key: cls._array_checksum(value) for key, value in sorted(weights.items())}
        combined = hashlib.sha256()
        for key in sorted(weights):
            combined.update(key.encode("ascii"))
            combined.update(np.asarray(weights[key], dtype=np.float32).tobytes())
        return {**pieces, 'combined': combined.hexdigest()[:16]}

    def _current_weight_sets(self) -> dict[str, dict[str, np.ndarray]]:
        out = {
            'value': self._weights(self.value_model.net),
            'policy': self._weights(self.policy_model.net),
        }
        if self.transition_model is not None:
            out['transition'] = self._weights(self.transition_model.net)
        if self.encoder_model is not None:
            out['encoder'] = self._weights(self.encoder_model.net)
        if self.decoder_model is not None:
            out['decoder'] = self._weights(self.decoder_model.net)
        return out

    @staticmethod
    def _local_masks(weights: dict[str, np.ndarray], lower_to_upper: int = 4, upper_to_lower: int = 4) -> dict[str, np.ndarray]:
        masks = {}
        for key, values in weights.items():
            if not key.startswith('W'):
                continue
            arr = np.asarray(values, dtype=np.float64)
            masks[key.replace('W', 'mask')] = adjacent_weight_mask(arr.shape[0], arr.shape[1], lower_to_upper, upper_to_lower)
        return masks

    def _locality_summary(self) -> dict[str, object]:
        kernels = {
            'value': self.value_initial,
            'policy': self.policy_initial,
        }
        if self.transition_initial is not None:
            kernels['transition'] = self.transition_initial
        if self.encoder_initial is not None:
            kernels['encoder'] = self.encoder_initial
        if self.decoder_initial is not None:
            kernels['decoder'] = self.decoder_initial
        out: dict[str, object] = {
            'enabled': True,
            'lower_to_upper': 4,
            'upper_to_lower': 4,
            'kernels': {},
        }
        kernel_rows: dict[str, object] = {}
        for kernel, weights in kernels.items():
            rows = []
            for name, mask in self._local_masks(weights).items():
                possible = int(mask.size)
                active = int(np.count_nonzero(mask))
                rows.append({
                    'layer': int(name.replace('mask', '')),
                    'shape': list(mask.shape),
                    'active_edges': active,
                    'possible_edges': possible,
                    'density': active / possible if possible else 0.0,
                })
            kernel_rows[kernel] = rows
        out['kernels'] = kernel_rows
        return out

    def _current_weight_checksums(self) -> dict[str, dict[str, object]]:
        return {
            kernel: self._weight_checksums(weights)
            for kernel, weights in self._current_weight_sets().items()
        }

    def _op_outputs_for_step(self, episode: int, step: int) -> dict[str, dict[str, object]]:
        grouped: dict[str, dict[str, object]] = {}
        for op in self.ops:
            if int(op['episode']) != int(episode) or int(op['step']) != int(step):
                continue
            kernel = str(op['kernel'])
            grouped.setdefault(kernel, {})[str(op['name'])] = {
                'op_index': int(op['op_index']),
                'output': op['output'],
            }
        return grouped

    def _reset_markers_for_step(self, episode: int, step: int) -> dict[str, bool]:
        kernels = ['encoder', 'decoder', 'transition', 'value', 'policy']
        markers = {kernel: False for kernel in kernels}
        for op in self.ops:
            if int(op['episode']) == int(episode) and int(op['step']) == int(step):
                markers[str(op['kernel'])] = markers.get(str(op['kernel']), False) or bool(op['reset_state'])
        return markers

    def _op_reset_state(self, kernel: str, episode: int) -> bool:
        if not self.continuous_state:
            return True
        previous = self._last_episode_by_kernel.get(kernel)
        self._last_episode_by_kernel[kernel] = int(episode)
        return previous is not None and previous != int(episode)

    def _record(
        self,
        *,
        kernel: str,
        name: str,
        ticks: int,
        alpha: float,
        gamma: float,
        top: np.ndarray,
        bottom: np.ndarray | None,
        clamp_bottom: bool,
        reset_state: bool,
        output: np.ndarray,
        episode: int,
        step: int,
    ) -> None:
        self.ops.append({
            'op_index': len(self.ops),
            'episode': episode,
            'step': step,
            'kernel': kernel,
            'name': name,
            'ticks': int(ticks),
            'alpha': float(alpha),
            'gamma': float(gamma),
            'top': as_float_list(top),
            'bottom': None if bottom is None else as_float_list(bottom),
            'clamp_top': True,
            'clamp_bottom': bool(clamp_bottom),
            'reset_state': bool(reset_state),
            'output': as_float_list(output),
        })

    def record_aif_terms(self, terms: AIFStepTerms, *, episode: int, step: int, action: int, done: bool = False) -> None:
        row: dict[str, object] = {
            'episode': int(episode),
            'step': int(step),
            'action': int(action),
            'done': bool(done),
        }
        row.update(terms.as_dict())
        self.aif_terms.append(row)

    def record_machine_step(
        self,
        *,
        episode: int,
        step: int,
        observation: np.ndarray,
        next_observation: np.ndarray,
        reward: float,
        action: int,
        done: bool,
        terms: AIFStepTerms,
    ) -> None:
        self.machine_steps.append({
            'episode': int(episode),
            'step': int(step),
            'reset_before_step': bool(step == 1 and episode > 1),
            'observation': as_float_list(observation),
            'next_observation': as_float_list(next_observation),
            'reward': float(reward),
            'action': int(action),
            'done': bool(done),
            'scalar_terms': terms.as_dict(),
            'kernel_outputs': self._op_outputs_for_step(episode, step),
            'reset_markers': self._reset_markers_for_step(episode, step),
            'learned_weight_checksums': self._current_weight_checksums(),
        })

    def _ticks(self, model: object, kind: str) -> int:
        base = getattr(model, f'n_{kind}')
        if kind == 'learn' or not getattr(model, 'adaptive_inference'):
            return int(base)
        cap = getattr(model, f'max_{kind}_ticks')
        return int(max(base, cap))

    def _engine_for(self, kernel: str, model: object):
        engine = getattr(self, f'{kernel}_engine', None)
        if engine is not None:
            return engine
        if kernel == 'value':
            return self.value_model._value_online_engine(target=False, alpha=0.0)
        if kernel == 'policy':
            return self.policy_model._policy_online_engine(alpha=0.0)
        return model._online_engine(alpha=0.0)

    def _bottom_for_kernel(self, kernel: str, bottom: np.ndarray) -> np.ndarray:
        arr = np.asarray(bottom, dtype=np.float64)
        return arr / self.value_model.value_scale if kernel == 'value' else arr

    def _output_for_kernel(self, kernel: str, engine: object) -> np.ndarray:
        out = np.asarray(engine.read_bottom(), dtype=np.float64)
        return out * self.value_model.value_scale if kernel == 'value' else out

    def _run_kernel_op(
        self,
        *,
        kernel: str,
        model: object,
        engine: object,
        name: str,
        ticks: int,
        alpha: float,
        gamma: float,
        top: np.ndarray,
        bottom: np.ndarray | None,
        clamp_bottom: bool,
        reset_state: bool,
        episode: int,
        step: int,
    ) -> np.ndarray:
        engine.run_op(OnlinePCOp(
            name=name,
            ticks=ticks,
            alpha=alpha,
            gamma=gamma,
            top=top,
            bottom=bottom,
            clamp_top=True,
            clamp_bottom=clamp_bottom,
            reset_state=reset_state,
        ))
        output = self._output_for_kernel(kernel, engine)
        self._record(
            kernel=kernel,
            name=name,
            ticks=ticks,
            alpha=alpha,
            gamma=gamma,
            top=top,
            bottom=bottom,
            clamp_bottom=clamp_bottom,
            reset_state=reset_state,
            output=output,
            episode=episode,
            step=step,
        )
        return output

    def _query_kernel(self, kernel: str, model: object, top: np.ndarray, *, name: str, episode: int, step: int) -> np.ndarray:
        top64 = np.asarray(top, dtype=np.float64)
        return self._run_kernel_op(
            kernel=kernel,
            model=model,
            engine=self._engine_for(kernel, model),
            name=name,
            ticks=self._ticks(model, 'query'),
            alpha=0.0,
            gamma=model.gamma_pc,
            top=top64,
            bottom=None,
            clamp_bottom=False,
            reset_state=self._op_reset_state(kernel, episode),
            episode=episode,
            step=step,
        )

    def _learn_kernel(self, kernel: str, model: object, top: np.ndarray, bottom: np.ndarray, *, episode: int, step: int) -> None:
        top64 = np.asarray(top, dtype=np.float64)
        target = self._bottom_for_kernel(kernel, bottom)
        engine = self._engine_for(kernel, model)
        reset_state = self._op_reset_state(kernel, episode)
        self._run_kernel_op(
            kernel=kernel,
            model=model,
            engine=engine,
            name=f'cartpole_{kernel}_infer',
            ticks=self._ticks(model, 'infer'),
            alpha=0.0,
            gamma=model.gamma_pc,
            top=top64,
            bottom=target,
            clamp_bottom=True,
            reset_state=reset_state,
            episode=episode,
            step=step,
        )
        self._run_kernel_op(
            kernel=kernel,
            model=model,
            engine=engine,
            name=f'cartpole_{kernel}_learn',
            ticks=self._ticks(model, 'learn'),
            alpha=model.lr,
            gamma=0.0,
            top=top64,
            bottom=target,
            clamp_bottom=True,
            reset_state=False,
            episode=episode,
            step=step,
        )
        model._copy_online_weights_to_live(engine)

    def value_query(self, state: np.ndarray, *, name: str, episode: int, step: int) -> np.ndarray:
        return self._query_kernel('value', self.value_model, state, name=name, episode=episode, step=step)

    def value_learn(self, state: np.ndarray, target_values: np.ndarray, *, episode: int, step: int) -> None:
        self._learn_kernel('value', self.value_model, state, target_values, episode=episode, step=step)

    def policy_query(self, state: np.ndarray, *, name: str, episode: int, step: int) -> np.ndarray:
        return self._query_kernel('policy', self.policy_model, state, name=name, episode=episode, step=step)

    def policy_learn(self, state: np.ndarray, target_logits: np.ndarray, *, episode: int, step: int) -> None:
        self._learn_kernel('policy', self.policy_model, state, target_logits, episode=episode, step=step)

    def transition_query(self, state: np.ndarray, action: int, *, name: str, episode: int, step: int) -> np.ndarray:
        if self.transition_model is None:
            raise RuntimeError("transition_query requires a PCTransitionModel")
        return self._query_kernel('transition', self.transition_model, self.transition_model._features_np(state, action), name=name, episode=episode, step=step)

    def transition_learn(self, state: np.ndarray, action: int, next_state: np.ndarray, *, episode: int, step: int) -> None:
        if self.transition_model is None:
            raise RuntimeError("transition_learn requires a PCTransitionModel")
        self._learn_kernel('transition', self.transition_model, self.transition_model._features_np(state, action), next_state, episode=episode, step=step)

    def observation_query(self, model: PCObservationModel, top: np.ndarray, *, kernel: str, name: str, episode: int, step: int) -> np.ndarray:
        return self._query_kernel(kernel, model, top, name=name, episode=episode, step=step)

    def observation_learn(self, model: PCObservationModel, top: np.ndarray, bottom: np.ndarray, *, kernel: str, episode: int, step: int) -> None:
        self._learn_kernel(kernel, model, top, bottom, episode=episode, step=step)

    def save(self, artifact_path: str, csv_path: str | None = None) -> None:
        initial_weight_checksums = {
            'value': self._weight_checksums(self.value_initial),
            'policy': self._weight_checksums(self.policy_initial),
        }
        if self.transition_initial is not None:
            initial_weight_checksums['transition'] = self._weight_checksums(self.transition_initial)
        if self.encoder_initial is not None:
            initial_weight_checksums['encoder'] = self._weight_checksums(self.encoder_initial)
        if self.decoder_initial is not None:
            initial_weight_checksums['decoder'] = self._weight_checksums(self.decoder_initial)
        machine_trace = {
            'format': 'cartpole_machine_trace_v1',
            'state_size': STATE_SIZE,
            'action_size': ACTION_SIZE,
            'hidden': int(self.args.hidden),
            'discount': float(self.args.discount),
            'aif_target_mode': str(self.args.aif_target_mode),
            'aif_epistemic_scale': float(self.args.aif_epistemic_scale),
            'aif_ambiguity_scale': float(self.args.aif_ambiguity_scale),
            'continuous_state': self.continuous_state,
            'initial_weight_checksums': initial_weight_checksums,
            'final_weight_checksums': self._current_weight_checksums(),
            'steps': self.machine_steps,
        }
        meta = {
            'format': 'cartpole_online_ops_v1',
            'state_size': STATE_SIZE,
            'action_size': ACTION_SIZE,
            'hidden': int(self.args.hidden),
            'discount': float(self.args.discount),
            'aif_target_mode': str(self.args.aif_target_mode),
            'aif_epistemic_scale': float(self.args.aif_epistemic_scale),
            'aif_ambiguity_scale': float(self.args.aif_ambiguity_scale),
            'value_scale': float(self.value_model.value_scale),
            'continuous_state': self.continuous_state,
            'has_transition': self.transition_model is not None,
            'has_encoder': self.encoder_model is not None,
            'has_decoder': self.decoder_model is not None,
            'locality': self._locality_summary(),
            'ops': self.ops,
            'aif_terms': self.aif_terms,
            'machine_trace': machine_trace,
        }
        os.makedirs(os.path.dirname(artifact_path) or '.', exist_ok=True)
        payload = {
            'meta_json': np.asarray(json.dumps(meta, indent=2)),
            'value_W0': self.value_initial['W0'],
            'value_b0': self.value_initial['b0'],
            'value_W1': self.value_initial['W1'],
            'value_b1': self.value_initial['b1'],
            'policy_W0': self.policy_initial['W0'],
            'policy_b0': self.policy_initial['b0'],
            'policy_W1': self.policy_initial['W1'],
            'policy_b1': self.policy_initial['b1'],
        }
        for kernel, weights in (('value', self.value_initial), ('policy', self.policy_initial)):
            for name, mask in self._local_masks(weights).items():
                payload[f'{kernel}_{name}'] = mask
        if self.transition_initial is not None:
            payload.update({
                'transition_W0': self.transition_initial['W0'],
                'transition_b0': self.transition_initial['b0'],
                'transition_W1': self.transition_initial['W1'],
                'transition_b1': self.transition_initial['b1'],
            })
            for name, mask in self._local_masks(self.transition_initial).items():
                payload[f'transition_{name}'] = mask
        if self.encoder_initial is not None:
            payload.update({
                'encoder_W0': self.encoder_initial['W0'],
                'encoder_b0': self.encoder_initial['b0'],
                'encoder_W1': self.encoder_initial['W1'],
                'encoder_b1': self.encoder_initial['b1'],
            })
            for name, mask in self._local_masks(self.encoder_initial).items():
                payload[f'encoder_{name}'] = mask
        if self.decoder_initial is not None:
            payload.update({
                'decoder_W0': self.decoder_initial['W0'],
                'decoder_b0': self.decoder_initial['b0'],
                'decoder_W1': self.decoder_initial['W1'],
                'decoder_b1': self.decoder_initial['b1'],
            })
            for name, mask in self._local_masks(self.decoder_initial).items():
                payload[f'decoder_{name}'] = mask
        np.savez(artifact_path, **payload)
        if csv_path:
            os.makedirs(os.path.dirname(csv_path) or '.', exist_ok=True)
            with open(csv_path, 'w', newline='') as f:
                fields = ['op_index', 'episode', 'step', 'kernel', 'name', 'ticks', 'alpha', 'gamma', 'clamp_top', 'clamp_bottom', 'reset_state', 'top', 'bottom', 'output']
                writer = csv.DictWriter(f, fieldnames=fields)
                writer.writeheader()
                for op in self.ops:
                    row = dict(op)
                    row['top'] = json.dumps(row['top'])
                    row['bottom'] = json.dumps(row['bottom'])
                    row['output'] = json.dumps(row['output'])
                    writer.writerow(row)
        artifact = os.path.abspath(artifact_path)
        trace_base = os.path.join(os.path.dirname(artifact), 'full_aif_machine_trace')
        with open(trace_base + '.json', 'w') as f:
            json.dump(machine_trace, f, indent=2)
        with open(trace_base + '.csv', 'w', newline='') as f:
            fields = [
                'episode', 'step', 'reset_before_step', 'done', 'action', 'reward',
                'efe_target', 'transition_error', 'decoder_recon_error',
                'encoder_checksum', 'decoder_checksum', 'transition_checksum',
                'value_checksum', 'policy_checksum',
            ]
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for row in self.machine_steps:
                terms = row['scalar_terms']
                checksums = row['learned_weight_checksums']
                writer.writerow({
                    'episode': row['episode'],
                    'step': row['step'],
                    'reset_before_step': int(bool(row['reset_before_step'])),
                    'done': int(bool(row['done'])),
                    'action': row['action'],
                    'reward': row['reward'],
                    'efe_target': terms['efe_target'],
                    'transition_error': terms['transition_error'],
                    'decoder_recon_error': terms['decoder_recon_error'],
                    'encoder_checksum': checksums.get('encoder', {}).get('combined', ''),
                    'decoder_checksum': checksums.get('decoder', {}).get('combined', ''),
                    'transition_checksum': checksums.get('transition', {}).get('combined', ''),
                    'value_checksum': checksums.get('value', {}).get('combined', ''),
                    'policy_checksum': checksums.get('policy', {}).get('combined', ''),
                })
