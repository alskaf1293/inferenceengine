#!/usr/bin/env python3
"""Numerical proof harness for soft-RL / augmented-AIF equivalence.

This module contains no environment-specific reward shaping or gait logic.  It
expresses a soft actor-critic update twice: once in Q notation and once in
expected-free-energy notation with G = -Q / temperature.  The audit verifies
that both forms produce the same targets, losses, gradients, and optimizer
updates on an identical transition batch.
"""

from __future__ import annotations

import argparse
import copy
import json
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class LocalMLP:
    """A neuron-local MLP state: each row owns its fan-in weights and bias."""

    weights: list[np.ndarray]
    biases: list[np.ndarray]

    def forward(self, value: np.ndarray, *, final_tanh: bool = False) -> np.ndarray:
        output, _activations, _preactivations = self.forward_cache(
            value, final_tanh=final_tanh
        )
        return output

    def forward_cache(
        self, value: np.ndarray, *, final_tanh: bool = False
    ) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
        state = np.asarray(value, dtype=self.weights[0].dtype)
        activations = [state]
        preactivations: list[np.ndarray] = []
        for index, (weight, bias) in enumerate(zip(self.weights, self.biases)):
            preactivation = weight @ state + bias
            preactivations.append(preactivation)
            state = preactivation
            if index + 1 < len(self.weights):
                state = np.maximum(state, 0.0)
            elif final_tanh:
                state = np.tanh(state)
            activations.append(state)
        return state, activations, preactivations

    def local_gradients(
        self,
        output_error: np.ndarray,
        activations: list[np.ndarray],
        preactivations: list[np.ndarray],
        *,
        final_tanh: bool = False,
    ) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray]:
        """Return adjacent-layer gradients and the error at the network input."""
        error = np.asarray(output_error, dtype=self.weights[0].dtype)
        weight_gradients: list[np.ndarray] = [np.empty(0)] * len(self.weights)
        bias_gradients: list[np.ndarray] = [np.empty(0)] * len(self.weights)
        for index in range(len(self.weights) - 1, -1, -1):
            if index + 1 == len(self.weights):
                if final_tanh:
                    error = error * (1.0 - activations[index + 1] ** 2)
            else:
                error = error * (preactivations[index] > 0.0)
            weight_gradients[index] = np.outer(error, activations[index])
            bias_gradients[index] = error.copy()
            error = self.weights[index].T @ error
        return weight_gradients, bias_gradients, error

    def apply_gradients(
        self,
        weight_gradients: list[np.ndarray],
        bias_gradients: list[np.ndarray],
        learning_rate: float,
        *,
        clip: float = 10.0,
    ) -> None:
        for index in range(len(self.weights)):
            self.weights[index] -= learning_rate * np.clip(
                weight_gradients[index], -clip, clip
            )
            self.biases[index] -= learning_rate * np.clip(
                bias_gradients[index], -clip, clip
            )

    def supervised_step(
        self,
        value: np.ndarray,
        target: np.ndarray,
        learning_rate: float,
        *,
        final_tanh: bool = False,
    ) -> tuple[np.ndarray, float]:
        output, activations, preactivations = self.forward_cache(
            value, final_tanh=final_tanh
        )
        error = output - np.asarray(target, dtype=output.dtype)
        gradients = self.local_gradients(
            error,
            activations,
            preactivations,
            final_tanh=final_tanh,
        )
        self.apply_gradients(gradients[0], gradients[1], learning_rate)
        return output, float(np.mean(error * error))

    def clone(self) -> "LocalMLP":
        return LocalMLP(
            [weight.copy() for weight in self.weights],
            [bias.copy() for bias in self.biases],
        )

    def polyak_from(self, source: "LocalMLP", rate: float) -> None:
        for index in range(len(self.weights)):
            self.weights[index] *= 1.0 - rate
            self.weights[index] += rate * source.weights[index]
            self.biases[index] *= 1.0 - rate
            self.biases[index] += rate * source.biases[index]


def fixed_round_shift(value: np.ndarray, shift: int) -> np.ndarray:
    """Signed ties-to-even integer shift used by the Q7.16 RTL."""
    value = np.asarray(value, dtype=np.int64)
    magnitude = np.abs(value)
    quotient = magnitude >> shift
    remainder = magnitude & ((1 << shift) - 1)
    half = 1 << (shift - 1)
    quotient += (
        (remainder > half) | ((remainder == half) & ((quotient & 1) != 0))
    ).astype(np.int64)
    return np.where(value < 0, -quotient, quotient)


@dataclass
class FixedLocalMLP:
    """Bit-true Q7.16 network with Q32 per-synapse update residue."""

    weight_accumulators: list[np.ndarray]
    bias_accumulators: list[np.ndarray]
    frac_bits: int = 16
    total_bits: int = 24
    gradient_bits: int = 32

    @classmethod
    def from_local(
        cls,
        source: LocalMLP,
        *,
        frac_bits: int = 16,
        total_bits: int = 24,
        gradient_bits: int = 32,
    ) -> "FixedLocalMLP":
        scale = 1 << frac_bits
        q_min, q_max = -(1 << (total_bits - 1)), (1 << (total_bits - 1)) - 1
        weights = [
            np.clip(np.rint(value * scale), q_min, q_max).astype(np.int64)
            << 16
            for value in source.weights
        ]
        biases = [
            np.clip(np.rint(value * scale), q_min, q_max).astype(np.int64)
            << 16
            for value in source.biases
        ]
        return cls(weights, biases, frac_bits, total_bits, gradient_bits)

    def visible_weights(self) -> list[np.ndarray]:
        return [self.saturate(fixed_round_shift(value, 16)) for value in self.weight_accumulators]

    def visible_biases(self) -> list[np.ndarray]:
        return [self.saturate(fixed_round_shift(value, 16)) for value in self.bias_accumulators]

    def saturate(self, value: np.ndarray) -> np.ndarray:
        return np.clip(value, -(1 << (self.total_bits - 1)), (1 << (self.total_bits - 1)) - 1).astype(np.int64)

    def quantize(self, value: np.ndarray | float) -> np.ndarray:
        return self.saturate(np.rint(np.asarray(value) * (1 << self.frac_bits)).astype(np.int64))

    def saturate_gradient(self, value: np.ndarray) -> np.ndarray:
        return np.clip(
            value,
            -(1 << (self.gradient_bits - 1)),
            (1 << (self.gradient_bits - 1)) - 1,
        ).astype(np.int64)

    def quantize_gradient(self, value: np.ndarray | float) -> np.ndarray:
        return self.saturate_gradient(
            np.rint(np.asarray(value) * (1 << self.frac_bits)).astype(np.int64)
        )

    def multiply(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        return self.saturate(fixed_round_shift(np.asarray(left, dtype=np.int64) * np.asarray(right, dtype=np.int64), self.frac_bits))

    def forward_cache(self, value: np.ndarray, *, final_tanh: bool = False) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
        state = self.quantize(value) if not np.issubdtype(np.asarray(value).dtype, np.integer) else self.saturate(value)
        activations = [state]
        preactivations: list[np.ndarray] = []
        weights, biases = self.visible_weights(), self.visible_biases()
        for index, (weight, bias) in enumerate(zip(weights, biases)):
            wide = weight @ state + (bias << self.frac_bits)
            preactivation = self.saturate(fixed_round_shift(wide, self.frac_bits))
            preactivations.append(preactivation)
            state = preactivation
            if index + 1 < len(weights):
                state = np.maximum(state, 0)
            elif final_tanh:
                lut_index = np.minimum(np.abs(state) >> (self.frac_bits - 8), 1024)
                lut = np.rint(np.tanh(np.arange(1025) / 256.0) * (1 << self.frac_bits)).astype(np.int64)
                state = lut[lut_index] * np.where(state < 0, -1, 1)
            activations.append(state)
        return state, activations, preactivations

    def forward_batch(self, values: np.ndarray, *, final_tanh: bool = False) -> np.ndarray:
        """Evaluate independent hardware lanes with identical bit-true math."""
        state = self.quantize(values) if not np.issubdtype(np.asarray(values).dtype, np.integer) else self.saturate(values)
        weights, biases = self.visible_weights(), self.visible_biases()
        for index, (weight, bias) in enumerate(zip(weights, biases)):
            wide = state @ weight.T + (bias[None, :] << self.frac_bits)
            state = self.saturate(fixed_round_shift(wide, self.frac_bits))
            if index + 1 < len(weights):
                state = np.maximum(state, 0)
            elif final_tanh:
                lut_index = np.minimum(np.abs(state) >> (self.frac_bits - 8), 1024)
                lut = np.rint(np.tanh(np.arange(1025) / 256.0) * (1 << self.frac_bits)).astype(np.int64)
                state = lut[lut_index] * np.where(state < 0, -1, 1)
        return state

    def local_gradients(self, output_error: np.ndarray, activations: list[np.ndarray], preactivations: list[np.ndarray], *, final_tanh: bool = False) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray]:
        error = self.quantize_gradient(output_error) if not np.issubdtype(np.asarray(output_error).dtype, np.integer) else self.saturate_gradient(output_error)
        weights = self.visible_weights()
        weight_gradients = [np.empty(0, dtype=np.int64)] * len(weights)
        bias_gradients = [np.empty(0, dtype=np.int64)] * len(weights)
        one = 1 << self.frac_bits
        for index in range(len(weights) - 1, -1, -1):
            if index + 1 == len(weights) and final_tanh:
                derivative = one - self.multiply(activations[index + 1], activations[index + 1])
                error = self.saturate_gradient(fixed_round_shift(error * derivative, self.frac_bits))
            elif index + 1 < len(weights):
                error = np.where(preactivations[index] > 0, error, 0)
            products = error[:, None] * activations[index][None, :]
            weight_gradients[index] = self.saturate_gradient(fixed_round_shift(products, self.frac_bits))
            bias_gradients[index] = error.copy()
            error = self.saturate_gradient(fixed_round_shift(weights[index].T @ error, self.frac_bits))
        return weight_gradients, bias_gradients, error

    def apply_gradients(self, weight_gradients: list[np.ndarray], bias_gradients: list[np.ndarray], learning_rate: float, *, modulation: float = 1.0, clip: float = 10.0) -> None:
        rate_q30 = int(np.rint(learning_rate * (1 << 30)))
        modulation_q = int(self.quantize(modulation))
        clip_q = int(self.quantize(clip))

        def modulate_and_clip(gradient: np.ndarray) -> np.ndarray:
            if modulation_q == 0:
                return np.zeros_like(gradient, dtype=np.int64)
            threshold = (clip_q << self.frac_bits) // abs(modulation_q)
            large = np.abs(gradient) > threshold
            result = np.empty_like(gradient, dtype=np.int64)
            safe = ~large
            result[safe] = fixed_round_shift(
                gradient[safe] * modulation_q, self.frac_bits
            )
            result[large] = np.where(
                (gradient[large] < 0) ^ (modulation_q < 0),
                -clip_q,
                clip_q,
            )
            return np.clip(result, -clip_q, clip_q)

        for index in range(len(self.weight_accumulators)):
            weight_modulated = modulate_and_clip(weight_gradients[index])
            bias_modulated = modulate_and_clip(bias_gradients[index])
            weight_delta = fixed_round_shift(weight_modulated * rate_q30, 14)
            bias_delta = fixed_round_shift(bias_modulated * rate_q30, 14)
            self.weight_accumulators[index] -= weight_delta
            self.bias_accumulators[index] -= bias_delta

    def supervised_step(self, value: np.ndarray, target: np.ndarray, learning_rate: float, *, final_tanh: bool = False) -> tuple[np.ndarray, float]:
        output, activations, preactivations = self.forward_cache(value, final_tanh=final_tanh)
        target_q = (
            self.quantize(target)
            if not np.issubdtype(np.asarray(target).dtype, np.integer)
            else self.saturate(target)
        )
        error = self.saturate(output - target_q)
        gradients = self.local_gradients(error, activations, preactivations, final_tanh=final_tanh)
        self.apply_gradients(gradients[0], gradients[1], learning_rate)
        return output, float(np.mean((error / (1 << self.frac_bits)) ** 2))

    def polyak_from(self, source: "FixedLocalMLP", rate: float) -> None:
        rate_q30 = int(np.rint(rate * (1 << 30)))
        for index in range(len(self.weight_accumulators)):
            self.weight_accumulators[index] += fixed_round_shift((source.weight_accumulators[index] - self.weight_accumulators[index]) * rate_q30, 30)
            self.bias_accumulators[index] += fixed_round_shift((source.bias_accumulators[index] - self.bias_accumulators[index]) * rate_q30, 30)

    def clone(self) -> "FixedLocalMLP":
        return FixedLocalMLP(
            [value.copy() for value in self.weight_accumulators],
            [value.copy() for value in self.bias_accumulators],
            self.frac_bits,
            self.total_bits,
            self.gradient_bits,
        )


def local_mlp_from_state(
    state: dict[str, torch.Tensor], layer_names: list[str]
) -> LocalMLP:
    """Copy a sequential MLP into independent local synaptic arrays."""
    weights = [state[f"{name}.weight"].detach().cpu().numpy().copy() for name in layer_names]
    biases = [state[f"{name}.bias"].detach().cpu().numpy().copy() for name in layer_names]
    return LocalMLP(weights, biases)


def soft_rl_target(
    reward: torch.Tensor,
    done: torch.Tensor,
    discount: float,
    next_q: torch.Tensor,
    next_log_probability: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    return reward + (1.0 - done) * discount * (
        next_q - temperature * next_log_probability
    )


def augmented_aif_g_target(
    reward: torch.Tensor,
    done: torch.Tensor,
    discount: float,
    next_g: torch.Tensor,
    next_log_probability: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    return -reward / temperature + (1.0 - done) * discount * (
        next_g + next_log_probability
    )


def soft_rl_critic_loss(
    q_values: tuple[torch.Tensor, ...], target_q: torch.Tensor
) -> torch.Tensor:
    return 0.5 * sum(F.mse_loss(value, target_q) for value in q_values)


def augmented_aif_g_loss(
    g_values: tuple[torch.Tensor, ...],
    target_g: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    # The temperature-squared factor makes the transformed objective exactly
    # equal to the Q objective, including its parameter gradients.
    return 0.5 * temperature**2 * sum(
        F.mse_loss(value, target_g) for value in g_values
    )


def soft_rl_actor_loss(
    minimum_q: torch.Tensor,
    log_probability: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    return (temperature * log_probability - minimum_q).mean()


def augmented_aif_actor_loss(
    corresponding_g: torch.Tensor,
    log_probability: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    # G = -Q/temperature, so temperature * (log pi + G) is the SAC loss.
    return temperature * (log_probability + corresponding_g).mean()


class Critic(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat((state, action), dim=1))


class SquashedGaussianActor(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.mean = nn.Linear(hidden, action_dim)
        self.log_std = nn.Linear(hidden, action_dim)

    def sample(
        self, state: torch.Tensor, noise: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.body(state)
        mean = self.mean(hidden)
        log_std = self.log_std(hidden).clamp(-5.0, 2.0)
        std = log_std.exp()
        raw_action = mean + std * noise
        action = torch.tanh(raw_action)
        log_probability = (
            -0.5 * (noise.square() + 2.0 * log_std + torch.log(
                torch.as_tensor(2.0 * torch.pi, device=state.device)
            ))
            - torch.log((1.0 - action.square()).clamp_min(1e-6))
        ).sum(dim=1, keepdim=True)
        return action, log_probability


class ExpectedFreeEnergyRole(nn.Module):
    """Twin expected-free-energy estimators with an exact soft-Q view."""

    def __init__(
        self, latent_dim: int, action_dim: int, hidden: int, temperature: float
    ) -> None:
        super().__init__()
        self.temperature = temperature
        self.energy_models = nn.ModuleList(
            [Critic(latent_dim, action_dim, hidden), Critic(latent_dim, action_dim, hidden)]
        )

    def forward(
        self, latent: torch.Tensor, action: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        return tuple(
            -model(latent, action) / self.temperature for model in self.energy_models
        )

    def q_values(
        self, latent: torch.Tensor, action: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        return tuple(-self.temperature * value for value in self(latent, action))


class AugmentedAlgorithm1(nn.Module):
    """Five-role learner with a soft-RL-equivalent policy/G control path."""

    role_names = ("encoder", "decoder", "transition", "policy", "g")

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        latent_dim: int,
        hidden: int,
        temperature: float,
    ) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, state_dim),
        )
        self.transition = nn.Sequential(
            nn.Linear(latent_dim + action_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, latent_dim),
        )
        self.policy = SquashedGaussianActor(latent_dim, action_dim, hidden)
        self.g = ExpectedFreeEnergyRole(latent_dim, action_dim, hidden, temperature)

    def prediction_error_loss(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        next_state: torch.Tensor,
    ) -> torch.Tensor:
        latent = self.encoder(state)
        next_latent_target = self.encoder(next_state).detach()
        reconstructed_state = self.decoder(latent)
        predicted_next_latent = self.transition(torch.cat((latent, action), dim=1))
        return F.mse_loss(reconstructed_state, state) + F.mse_loss(
            predicted_next_latent, next_latent_target
        )


@dataclass(frozen=True)
class AuditResult:
    target_identity_error: float
    critic_loss_error: float
    critic_gradient_error: float
    critic_update_error: float
    actor_loss_error: float
    actor_gradient_error: float
    actor_update_error: float
    five_role_loss_error: float
    five_role_gradient_error: float
    five_role_update_error: float
    five_role_prediction_loss_error: float
    tolerance: float
    passed: bool


@dataclass(frozen=True)
class PredictiveCodingAuditResult:
    role: str
    loss: float
    maximum_gradient_error: float
    minimum_gradient_cosine: float
    maximum_update_error: float
    tolerance: float
    passed: bool


def maximum_tensor_error(left: list[torch.Tensor], right: list[torch.Tensor]) -> float:
    return max(
        (float((a - b).abs().max().detach().cpu()) for a, b in zip(left, right)),
        default=0.0,
    )


def gradients(module: nn.Module) -> list[torch.Tensor]:
    return [
        torch.zeros_like(parameter) if parameter.grad is None else parameter.grad.detach().clone()
        for parameter in module.parameters()
    ]


def parameters(module: nn.Module) -> list[torch.Tensor]:
    return [parameter.detach().clone() for parameter in module.parameters()]


def fixed_prediction_pc_gradients(
    network: nn.Sequential,
    network_input: torch.Tensor,
    target: torch.Tensor,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Return MSE gradients from layer-local fixed-prediction error messages."""
    module_inputs: list[torch.Tensor] = []
    activity = network_input
    for module in network:
        module_inputs.append(activity)
        activity = module(activity)
    loss = F.mse_loss(activity, target)
    error = 2.0 * (activity - target) / activity.numel()
    local_gradients, _input_error = local_mlp_gradients_from_output_error(
        network, module_inputs, error
    )
    return loss.detach(), local_gradients


def local_mlp_gradients_from_output_error(
    network: nn.Sequential,
    module_inputs: list[torch.Tensor],
    output_error: torch.Tensor,
) -> tuple[list[torch.Tensor], torch.Tensor]:
    """Propagate a supplied boundary error using adjacent-layer messages only."""
    error = output_error
    local_gradients: dict[int, torch.Tensor] = {}
    for index in range(len(network) - 1, -1, -1):
        module = network[index]
        module_input = module_inputs[index]
        if isinstance(module, nn.Linear):
            local_gradients[id(module.weight)] = error.transpose(0, 1) @ module_input
            local_gradients[id(module.bias)] = error.sum(dim=0)
            error = error @ module.weight.detach()
        elif isinstance(module, nn.ReLU):
            error = error * (module_input > 0.0).to(error.dtype)
        else:
            raise TypeError(f"unsupported predictive-coding module: {type(module).__name__}")
    return (
        [local_gradients[id(parameter)] for parameter in network.parameters()],
        error,
    )


def sequential_forward_with_inputs(
    network: nn.Sequential, network_input: torch.Tensor
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    inputs: list[torch.Tensor] = []
    activity = network_input
    for module in network:
        inputs.append(activity)
        activity = module(activity)
    return activity, inputs


def sample_policy_locally(
    actor: nn.Module,
    observations: torch.Tensor,
    noise: torch.Tensor,
) -> dict[str, torch.Tensor | list[torch.Tensor]]:
    features = actor.extract_features(observations, actor.features_extractor)
    latent, latent_inputs = sequential_forward_with_inputs(actor.latent_pi, features)
    mean = actor.mu(latent)
    raw_log_std = actor.log_std(latent)
    log_std = raw_log_std.clamp(-20.0, 2.0)
    std = log_std.exp()
    raw_action = mean + std * noise
    action = torch.tanh(raw_action)
    correction = torch.log((1.0 - action.square()).clamp_min(1e-6))
    log_probability = (
        -0.5
        * (
            noise.square()
            + 2.0 * log_std
            + torch.log(torch.as_tensor(2.0 * torch.pi, device=action.device))
        )
        - correction
    ).sum(dim=1, keepdim=True)
    return {
        "features": features,
        "latent": latent,
        "latent_inputs": latent_inputs,
        "mean": mean,
        "raw_log_std": raw_log_std,
        "log_std": log_std,
        "std": std,
        "noise": noise,
        "raw_action": raw_action,
        "action": action,
        "log_probability": log_probability,
    }


def local_policy_gradients(
    actor: nn.Module,
    critic: nn.Module,
    observations: torch.Tensor,
    cache: dict[str, torch.Tensor | list[torch.Tensor]],
    temperature: torch.Tensor,
) -> list[torch.Tensor]:
    """Compute the SAC/AIF policy gradient using only graph-local errors."""
    action = cache["action"]
    latent = cache["latent"]
    raw_log_std = cache["raw_log_std"]
    std = cache["std"]
    noise = cache["noise"]
    latent_inputs = cache["latent_inputs"]
    assert isinstance(action, torch.Tensor)
    assert isinstance(latent, torch.Tensor)
    assert isinstance(raw_log_std, torch.Tensor)
    assert isinstance(std, torch.Tensor)
    assert isinstance(noise, torch.Tensor)
    assert isinstance(latent_inputs, list)

    critic_input = torch.cat((observations.float(), action.detach()), dim=1)
    q_values = [network(critic_input) for network in critic.q_networks]
    selected = torch.cat(q_values, dim=1).argmin(dim=1)
    action_error = torch.zeros_like(action)
    batch_size = observations.shape[0]
    for index, network in enumerate(critic.q_networks):
        _output, network_inputs = sequential_forward_with_inputs(network, critic_input)
        q_error = -(selected == index).to(action.dtype).reshape(-1, 1) / batch_size
        _parameter_gradients, network_input_error = local_mlp_gradients_from_output_error(
            network, network_inputs, q_error
        )
        action_error.add_(network_input_error[:, -action.shape[1] :])

    one_minus_square = 1.0 - action.detach().square()
    correction_error = torch.where(
        one_minus_square > 1e-6,
        2.0 * action.detach(),
        torch.zeros_like(action),
    )
    raw_action_error = action_error * one_minus_square
    entropy_scale = temperature.detach() / batch_size
    mean_error = raw_action_error + entropy_scale * correction_error
    log_std_error = raw_action_error * (std.detach() * noise.detach()) + entropy_scale * (
        -1.0 + correction_error * std.detach() * noise.detach()
    )
    clamp_mask = ((raw_log_std.detach() >= -20.0) & (raw_log_std.detach() <= 2.0)).to(
        log_std_error.dtype
    )
    raw_log_std_error = log_std_error * clamp_mask

    mu_weight_gradient = mean_error.transpose(0, 1) @ latent.detach()
    mu_bias_gradient = mean_error.sum(dim=0)
    log_std_weight_gradient = raw_log_std_error.transpose(0, 1) @ latent.detach()
    log_std_bias_gradient = raw_log_std_error.sum(dim=0)
    latent_error = (
        mean_error @ actor.mu.weight.detach()
        + raw_log_std_error @ actor.log_std.weight.detach()
    )
    latent_gradients, _feature_error = local_mlp_gradients_from_output_error(
        actor.latent_pi, latent_inputs, latent_error
    )
    return latent_gradients + [
        mu_weight_gradient,
        mu_bias_gradient,
        log_std_weight_gradient,
        log_std_bias_gradient,
    ]


def run_transition_pc_audit(
    seed: int, tolerance: float, device: torch.device
) -> PredictiveCodingAuditResult:
    torch.manual_seed(seed)
    batch_size, state_dim, action_dim = 256, 17, 6
    network_reference = nn.Sequential(
        nn.Linear(state_dim + action_dim, 256),
        nn.ReLU(),
        nn.Linear(256, 256),
        nn.ReLU(),
        nn.Linear(256, state_dim),
    ).to(device)
    network_pc = copy.deepcopy(network_reference)
    network_input = torch.randn(batch_size, state_dim + action_dim, device=device)
    target = torch.randn(batch_size, state_dim, device=device)

    reference_loss = F.mse_loss(network_reference(network_input), target)
    reference_loss.backward()
    reference_gradients = gradients(network_reference)
    pc_loss, pc_gradients = fixed_prediction_pc_gradients(
        network_pc, network_input, target
    )

    gradient_error = maximum_tensor_error(reference_gradients, pc_gradients)
    cosines: list[float] = []
    for reference_gradient, pc_gradient in zip(reference_gradients, pc_gradients):
        denominator = reference_gradient.norm() * pc_gradient.norm()
        cosine = (
            1.0
            if float(denominator) == 0.0
            else float(
                torch.sum(reference_gradient * pc_gradient).div(denominator).detach().cpu()
            )
        )
        cosines.append(cosine)

    learning_rate = 3e-4
    with torch.no_grad():
        for parameter, gradient in zip(network_reference.parameters(), reference_gradients):
            parameter.add_(gradient, alpha=-learning_rate)
        for parameter, gradient in zip(network_pc.parameters(), pc_gradients):
            parameter.add_(gradient, alpha=-learning_rate)
    update_error = maximum_tensor_error(
        parameters(network_reference), parameters(network_pc)
    )
    passed = (
        abs(float(reference_loss.detach().cpu()) - float(pc_loss.cpu())) <= tolerance
        and gradient_error <= tolerance
        and update_error <= tolerance
        and min(cosines) >= 1.0 - tolerance
    )
    return PredictiveCodingAuditResult(
        role="transition",
        loss=float(reference_loss.detach().cpu()),
        maximum_gradient_error=gradient_error,
        minimum_gradient_cosine=min(cosines),
        maximum_update_error=update_error,
        tolerance=tolerance,
        passed=passed,
    )


def run_policy_pc_audit(
    checkpoint: str, seed: int, tolerance: float, device: torch.device
) -> PredictiveCodingAuditResult:
    import gymnasium as gym
    from stable_baselines3 import SAC
    from stable_baselines3.common.save_util import load_from_zip_file

    torch.manual_seed(seed)
    _data, checkpoint_parameters, _variables = load_from_zip_file(
        checkpoint, device=device
    )
    env = gym.make("Walker2d-v5")
    model = SAC("MlpPolicy", env, device=device, verbose=0)
    model.policy.load_state_dict(checkpoint_parameters["policy"])
    env.close()
    actor_reference = copy.deepcopy(model.actor)
    actor_pc = copy.deepcopy(model.actor)
    critic = copy.deepcopy(model.critic)
    for parameter in critic.parameters():
        parameter.requires_grad_(False)
    batch_size = 256
    observation_dim = int(np.prod(model.observation_space.shape))
    action_dim = int(np.prod(model.action_space.shape))
    observations = torch.randn(
        batch_size, observation_dim, dtype=torch.float32, device=device
    )
    noise = torch.randn(batch_size, action_dim, device=device)
    temperature = torch.as_tensor(0.2, dtype=torch.float32, device=device)

    reference_cache = sample_policy_locally(actor_reference, observations, noise)
    reference_action = reference_cache["action"]
    reference_log_probability = reference_cache["log_probability"]
    assert isinstance(reference_action, torch.Tensor)
    assert isinstance(reference_log_probability, torch.Tensor)
    reference_q = torch.cat(
        critic(observations, reference_action), dim=1
    ).min(dim=1, keepdim=True).values
    reference_loss = (
        temperature * reference_log_probability - reference_q
    ).mean()
    reference_loss.backward()
    reference_gradients = gradients(actor_reference)

    pc_cache = sample_policy_locally(actor_pc, observations, noise)
    pc_action = pc_cache["action"]
    pc_log_probability = pc_cache["log_probability"]
    assert isinstance(pc_action, torch.Tensor)
    assert isinstance(pc_log_probability, torch.Tensor)
    pc_q = torch.cat(critic(observations, pc_action), dim=1).min(
        dim=1, keepdim=True
    ).values
    pc_loss = (temperature * pc_log_probability - pc_q).mean()
    pc_gradients = local_policy_gradients(
        actor_pc, critic, observations, pc_cache, temperature
    )

    gradient_error = maximum_tensor_error(reference_gradients, pc_gradients)
    cosines: list[float] = []
    for reference_gradient, pc_gradient in zip(reference_gradients, pc_gradients):
        denominator = reference_gradient.norm() * pc_gradient.norm()
        cosine = (
            1.0
            if float(denominator) == 0.0
            else float(
                torch.sum(reference_gradient * pc_gradient).div(denominator).detach().cpu()
            )
        )
        cosines.append(cosine)

    learning_rate = 3e-4
    with torch.no_grad():
        for parameter, gradient in zip(actor_reference.parameters(), reference_gradients):
            parameter.add_(gradient, alpha=-learning_rate)
        for parameter, gradient in zip(actor_pc.parameters(), pc_gradients):
            parameter.add_(gradient, alpha=-learning_rate)
    update_error = maximum_tensor_error(parameters(actor_reference), parameters(actor_pc))
    passed = (
        abs(float(reference_loss.detach().cpu()) - float(pc_loss.detach().cpu()))
        <= tolerance
        and gradient_error <= tolerance
        and update_error <= tolerance
        and min(cosines) >= 1.0 - tolerance
    )
    return PredictiveCodingAuditResult(
        role="policy",
        loss=float(reference_loss.detach().cpu()),
        maximum_gradient_error=gradient_error,
        minimum_gradient_cosine=min(cosines),
        maximum_update_error=update_error,
        tolerance=tolerance,
        passed=passed,
    )


def run_audit(seed: int, tolerance: float, device: torch.device) -> AuditResult:
    torch.manual_seed(seed)
    batch_size, state_dim, action_dim, hidden = 64, 17, 6, 32
    discount, temperature, learning_rate = 0.99, 0.2, 3e-4

    state = torch.randn(batch_size, state_dim, device=device)
    next_state = torch.randn(batch_size, state_dim, device=device)
    replay_action = torch.tanh(torch.randn(batch_size, action_dim, device=device))
    reward = torch.randn(batch_size, 1, device=device)
    done = (torch.rand(batch_size, 1, device=device) < 0.1).float()
    actor_noise = torch.randn(batch_size, action_dim, device=device)
    next_noise = torch.randn(batch_size, action_dim, device=device)

    actor_reference = SquashedGaussianActor(state_dim, action_dim, hidden).to(device)
    critics_reference = nn.ModuleList(
        [Critic(state_dim, action_dim, hidden), Critic(state_dim, action_dim, hidden)]
    ).to(device)
    target_critics = copy.deepcopy(critics_reference).to(device)

    with torch.no_grad():
        next_action, next_log_probability = actor_reference.sample(next_state, next_noise)
        next_q_values = torch.cat(
            [critic(next_state, next_action) for critic in target_critics], dim=1
        )
        next_q = next_q_values.min(dim=1, keepdim=True).values
        target_q = soft_rl_target(
            reward, done, discount, next_q, next_log_probability, temperature
        )
        next_g = (-next_q_values / temperature).max(dim=1, keepdim=True).values
        target_g = augmented_aif_g_target(
            reward, done, discount, next_g, next_log_probability, temperature
        )

    target_identity_error = float((target_g + target_q / temperature).abs().max().cpu())

    critics_rl = copy.deepcopy(critics_reference)
    critics_aif = copy.deepcopy(critics_reference)
    critic_opt_rl = torch.optim.Adam(critics_rl.parameters(), lr=learning_rate)
    critic_opt_aif = torch.optim.Adam(critics_aif.parameters(), lr=learning_rate)

    q_rl = tuple(critic(state, replay_action) for critic in critics_rl)
    critic_loss_rl = soft_rl_critic_loss(q_rl, target_q)
    critic_opt_rl.zero_grad()
    critic_loss_rl.backward()
    critic_gradients_rl = gradients(critics_rl)

    q_aif = tuple(critic(state, replay_action) for critic in critics_aif)
    g_aif = tuple(-value / temperature for value in q_aif)
    critic_loss_aif = augmented_aif_g_loss(g_aif, target_g, temperature)
    critic_opt_aif.zero_grad()
    critic_loss_aif.backward()
    critic_gradients_aif = gradients(critics_aif)

    critic_loss_error = float((critic_loss_rl - critic_loss_aif).abs().detach().cpu())
    critic_gradient_error = maximum_tensor_error(critic_gradients_rl, critic_gradients_aif)
    critic_opt_rl.step()
    critic_opt_aif.step()
    critic_update_error = maximum_tensor_error(parameters(critics_rl), parameters(critics_aif))

    actor_rl = copy.deepcopy(actor_reference)
    actor_aif = copy.deepcopy(actor_reference)
    actor_opt_rl = torch.optim.Adam(actor_rl.parameters(), lr=learning_rate)
    actor_opt_aif = torch.optim.Adam(actor_aif.parameters(), lr=learning_rate)
    frozen_critics = copy.deepcopy(critics_reference)
    for parameter in frozen_critics.parameters():
        parameter.requires_grad_(False)

    action_rl, log_probability_rl = actor_rl.sample(state, actor_noise)
    q_policy_rl = torch.cat(
        [critic(state, action_rl) for critic in frozen_critics], dim=1
    ).min(dim=1, keepdim=True).values
    actor_loss_rl = soft_rl_actor_loss(q_policy_rl, log_probability_rl, temperature)
    actor_opt_rl.zero_grad()
    actor_loss_rl.backward()
    actor_gradients_rl = gradients(actor_rl)

    action_aif, log_probability_aif = actor_aif.sample(state, actor_noise)
    q_policy_aif = torch.cat(
        [critic(state, action_aif) for critic in frozen_critics], dim=1
    )
    corresponding_g = (-q_policy_aif / temperature).max(dim=1, keepdim=True).values
    actor_loss_aif = augmented_aif_actor_loss(
        corresponding_g, log_probability_aif, temperature
    )
    actor_opt_aif.zero_grad()
    actor_loss_aif.backward()
    actor_gradients_aif = gradients(actor_aif)

    actor_loss_error = float((actor_loss_rl - actor_loss_aif).abs().detach().cpu())
    actor_gradient_error = maximum_tensor_error(actor_gradients_rl, actor_gradients_aif)
    actor_opt_rl.step()
    actor_opt_aif.step()
    actor_update_error = maximum_tensor_error(parameters(actor_rl), parameters(actor_aif))

    engine_reference = AugmentedAlgorithm1(
        state_dim, action_dim, state_dim, hidden, temperature
    ).to(device)
    engine_aif = copy.deepcopy(engine_reference)
    engine_opt_reference = torch.optim.Adam(engine_reference.parameters(), lr=learning_rate)
    engine_opt_aif = torch.optim.Adam(engine_aif.parameters(), lr=learning_rate)

    latent_reference = engine_reference.encoder(state)
    policy_action_reference, policy_log_probability_reference = (
        engine_reference.policy.sample(latent_reference, actor_noise)
    )
    q_reference = engine_reference.g.q_values(latent_reference, replay_action)
    policy_q_reference = torch.cat(
        engine_reference.g.q_values(latent_reference, policy_action_reference), dim=1
    ).min(dim=1, keepdim=True).values
    prediction_loss_reference = engine_reference.prediction_error_loss(
        state, replay_action, next_state
    )
    five_role_loss_reference = (
        soft_rl_critic_loss(q_reference, target_q)
        + soft_rl_actor_loss(
            policy_q_reference, policy_log_probability_reference, temperature
        )
        + prediction_loss_reference
    )
    engine_opt_reference.zero_grad()
    five_role_loss_reference.backward()
    five_role_gradients_reference = gradients(engine_reference)

    latent_aif = engine_aif.encoder(state)
    policy_action_aif, policy_log_probability_aif = engine_aif.policy.sample(
        latent_aif, actor_noise
    )
    g_aif_values = engine_aif.g(latent_aif, replay_action)
    policy_g_aif = torch.cat(
        engine_aif.g(latent_aif, policy_action_aif), dim=1
    ).max(dim=1, keepdim=True).values
    prediction_loss_aif = engine_aif.prediction_error_loss(
        state, replay_action, next_state
    )
    five_role_loss_aif = (
        augmented_aif_g_loss(g_aif_values, target_g, temperature)
        + augmented_aif_actor_loss(
            policy_g_aif, policy_log_probability_aif, temperature
        )
        + prediction_loss_aif
    )
    engine_opt_aif.zero_grad()
    five_role_loss_aif.backward()
    five_role_gradients_aif = gradients(engine_aif)

    five_role_loss_error = float(
        (five_role_loss_reference - five_role_loss_aif).abs().detach().cpu()
    )
    five_role_prediction_loss_error = float(
        (prediction_loss_reference - prediction_loss_aif).abs().detach().cpu()
    )
    five_role_gradient_error = maximum_tensor_error(
        five_role_gradients_reference, five_role_gradients_aif
    )
    engine_opt_reference.step()
    engine_opt_aif.step()
    five_role_update_error = maximum_tensor_error(
        parameters(engine_reference), parameters(engine_aif)
    )

    errors = (
        target_identity_error,
        critic_loss_error,
        critic_gradient_error,
        critic_update_error,
        actor_loss_error,
        actor_gradient_error,
        actor_update_error,
        five_role_loss_error,
        five_role_gradient_error,
        five_role_update_error,
        five_role_prediction_loss_error,
    )
    return AuditResult(
        target_identity_error=target_identity_error,
        critic_loss_error=critic_loss_error,
        critic_gradient_error=critic_gradient_error,
        critic_update_error=critic_update_error,
        actor_loss_error=actor_loss_error,
        actor_gradient_error=actor_gradient_error,
        actor_update_error=actor_update_error,
        five_role_loss_error=five_role_loss_error,
        five_role_gradient_error=five_role_gradient_error,
        five_role_update_error=five_role_update_error,
        five_role_prediction_loss_error=five_role_prediction_loss_error,
        tolerance=tolerance,
        passed=max(errors) <= tolerance,
    )


def train_walker(args: argparse.Namespace) -> int:
    """Train Walker2d with SAC machinery written in transformed AIF notation."""
    import gymnasium as gym
    from stable_baselines3 import SAC
    from stable_baselines3.common.utils import get_parameters_by_name, polyak_update

    class EquivalentAIFSAC(SAC):
        def _setup_model(self) -> None:
            super()._setup_model()
            observation_dim = int(np.prod(self.observation_space.shape))
            action_dim = int(np.prod(self.action_space.shape))
            self.encoder_role = nn.Identity().to(self.device)
            self.decoder_role = nn.Identity().to(self.device)
            self.transition_role = nn.Sequential(
                nn.Linear(observation_dim + action_dim, 256),
                nn.ReLU(),
                nn.Linear(256, 256),
                nn.ReLU(),
                nn.Linear(256, observation_dim),
            ).to(self.device)
            self.transition_optimizer = torch.optim.Adam(
                self.transition_role.parameters(), lr=self.lr_schedule(1.0)
            )
            self.use_pc_transition = False
            self.use_pc_g = False
            self.use_pc_policy = False

        def _get_torch_save_params(self) -> tuple[list[str], list[str]]:
            state_dicts, variables = super()._get_torch_save_params()
            return state_dicts + ["transition_role", "transition_optimizer"], variables

        def train(self, gradient_steps: int, batch_size: int = 64) -> None:
            self.policy.set_training_mode(True)
            optimizers = [self.actor.optimizer, self.critic.optimizer]
            if self.ent_coef_optimizer is not None:
                optimizers.append(self.ent_coef_optimizer)
            self._update_learning_rate(optimizers)

            temperature_values: list[float] = []
            actor_losses: list[float] = []
            g_losses: list[float] = []
            transition_losses: list[float] = []
            entropy_losses: list[float] = []
            for gradient_step in range(gradient_steps):
                replay = self.replay_buffer.sample(
                    batch_size, env=self._vec_normalize_env
                )
                discounts = replay.discounts if replay.discounts is not None else self.gamma
                if self.use_sde:
                    self.actor.reset_noise()

                policy_cache = None
                if self.use_pc_policy:
                    with torch.no_grad():
                        policy_features = self.actor.extract_features(
                            replay.observations, self.actor.features_extractor
                        )
                        policy_latent = self.actor.latent_pi(policy_features)
                        policy_noise = torch.randn_like(self.actor.mu(policy_latent))
                    policy_cache = sample_policy_locally(
                        self.actor, replay.observations, policy_noise
                    )
                    policy_actions = policy_cache["action"]
                    log_probability = policy_cache["log_probability"]
                    assert isinstance(policy_actions, torch.Tensor)
                    assert isinstance(log_probability, torch.Tensor)
                else:
                    policy_actions, log_probability = self.actor.action_log_prob(
                        replay.observations
                    )
                    log_probability = log_probability.reshape(-1, 1)
                entropy_loss = None
                if self.ent_coef_optimizer is not None and self.log_ent_coef is not None:
                    temperature = torch.exp(self.log_ent_coef.detach())
                    entropy_loss = -(
                        self.log_ent_coef
                        * (log_probability + float(self.target_entropy)).detach()
                    ).mean()
                else:
                    temperature = self.ent_coef_tensor
                temperature_values.append(float(temperature.detach().cpu()))
                if entropy_loss is not None and self.ent_coef_optimizer is not None:
                    self.ent_coef_optimizer.zero_grad()
                    entropy_loss.backward()
                    self.ent_coef_optimizer.step()
                    entropy_losses.append(float(entropy_loss.detach().cpu()))

                transition_observation = replay.observations.float()
                transition_action = replay.actions.float()
                transition_next_observation = replay.next_observations.float()
                encoded_observation = self.encoder_role(transition_observation)
                decoded_observation = self.decoder_role(encoded_observation)
                self.transition_optimizer.zero_grad()
                transition_input = torch.cat(
                    (encoded_observation, transition_action), dim=1
                )
                if self.use_pc_transition:
                    transition_loss, local_gradients = fixed_prediction_pc_gradients(
                        self.transition_role,
                        transition_input,
                        transition_next_observation,
                    )
                    for parameter, local_gradient in zip(
                        self.transition_role.parameters(), local_gradients
                    ):
                        parameter.grad = local_gradient
                    transition_loss = transition_loss + F.mse_loss(
                        decoded_observation, transition_observation
                    ).detach()
                else:
                    predicted_next_observation = self.transition_role(transition_input)
                    transition_loss = F.mse_loss(
                        predicted_next_observation, transition_next_observation
                    ) + F.mse_loss(decoded_observation, transition_observation)
                    transition_loss.backward()
                self.transition_optimizer.step()
                transition_losses.append(float(transition_loss.detach().cpu()))

                with torch.no_grad():
                    next_action, next_log_probability = self.actor.action_log_prob(
                        replay.next_observations
                    )
                    next_q_all = torch.cat(
                        self.critic_target(replay.next_observations, next_action), dim=1
                    )
                    next_g = (-next_q_all / temperature).max(dim=1, keepdim=True).values
                    target_g = -replay.rewards / temperature + (
                        1.0 - replay.dones
                    ) * discounts * (
                        next_g + next_log_probability.reshape(-1, 1)
                    )

                current_q = self.critic(replay.observations, replay.actions)
                current_g = tuple(-value / temperature for value in current_q)
                g_loss = augmented_aif_g_loss(
                    current_g, target_g, float(temperature.detach().cpu())
                )
                self.critic.optimizer.zero_grad()
                if self.use_pc_g:
                    critic_input = torch.cat(
                        (replay.observations.float(), replay.actions.float()), dim=1
                    )
                    equivalent_q_target = -temperature * target_g
                    for q_network in self.critic.q_networks:
                        _local_loss, local_gradients = fixed_prediction_pc_gradients(
                            q_network, critic_input, equivalent_q_target
                        )
                        for parameter, local_gradient in zip(
                            q_network.parameters(), local_gradients
                        ):
                            parameter.grad = 0.5 * local_gradient
                else:
                    g_loss.backward()
                self.critic.optimizer.step()
                g_losses.append(float(g_loss.detach().cpu()))

                q_for_policy = torch.cat(
                    self.critic(replay.observations, policy_actions), dim=1
                )
                policy_g = (-q_for_policy / temperature).max(
                    dim=1, keepdim=True
                ).values
                actor_loss = augmented_aif_actor_loss(
                    policy_g,
                    log_probability,
                    float(temperature.detach().cpu()),
                )
                self.actor.optimizer.zero_grad()
                if self.use_pc_policy:
                    assert policy_cache is not None
                    actor_local_gradients = local_policy_gradients(
                        self.actor,
                        self.critic,
                        replay.observations,
                        policy_cache,
                        temperature,
                    )
                    for parameter, local_gradient in zip(
                        self.actor.parameters(), actor_local_gradients
                    ):
                        parameter.grad = local_gradient
                else:
                    actor_loss.backward()
                self.actor.optimizer.step()
                actor_losses.append(float(actor_loss.detach().cpu()))

                if gradient_step % self.target_update_interval == 0:
                    polyak_update(
                        self.critic.parameters(), self.critic_target.parameters(), self.tau
                    )
                    batch_stats = get_parameters_by_name(self.critic, ["running_"])
                    target_batch_stats = get_parameters_by_name(
                        self.critic_target, ["running_"]
                    )
                    polyak_update(batch_stats, target_batch_stats, 1.0)

            self._n_updates += gradient_steps
            self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
            self.logger.record("train/ent_coef", np.mean(temperature_values))
            self.logger.record("train/actor_loss", np.mean(actor_losses))
            self.logger.record("train/g_loss", np.mean(g_losses))
            self.logger.record("train/transition_loss", np.mean(transition_losses))
            if entropy_losses:
                self.logger.record("train/ent_coef_loss", np.mean(entropy_losses))

    env = gym.make("Walker2d-v5")
    model = EquivalentAIFSAC(
        "MlpPolicy",
        env,
        seed=args.seed,
        device=args.device,
        learning_starts=args.learning_starts,
        batch_size=args.batch_size,
        buffer_size=args.buffer_size,
        gamma=args.discount,
        verbose=0,
    )
    if args.load_checkpoint:
        source = SAC.load(args.load_checkpoint, device=args.device)
        model.policy.load_state_dict(source.policy.state_dict())
        model.actor.optimizer.load_state_dict(source.actor.optimizer.state_dict())
        model.critic.optimizer.load_state_dict(source.critic.optimizer.state_dict())
        if (
            model.ent_coef_optimizer is not None
            and source.ent_coef_optimizer is not None
            and model.log_ent_coef is not None
            and source.log_ent_coef is not None
        ):
            model.ent_coef_optimizer.load_state_dict(
                source.ent_coef_optimizer.state_dict()
            )
            model.log_ent_coef.data.copy_(source.log_ent_coef.data)
        model.learning_starts = 0
    model.use_pc_transition = args.pc_transition
    model.use_pc_g = args.pc_g
    model.use_pc_policy = args.pc_policy
    started = time.perf_counter()
    model.learn(total_timesteps=args.timesteps, progress_bar=False)
    elapsed = time.perf_counter() - started

    returns: list[float] = []
    lengths: list[int] = []
    for episode in range(args.eval_episodes):
        observation, _ = env.reset(seed=args.seed + 100_000 + episode)
        total_return = 0.0
        for step in range(1000):
            action, _ = model.predict(observation, deterministic=True)
            observation, reward, terminated, truncated, _ = env.step(action)
            total_return += float(reward)
            if terminated or truncated:
                break
        returns.append(total_return)
        lengths.append(step + 1)
    env.close()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    model.save(output)
    result = {
        "method": "five_role_identity_observation_augmented_aif",
        "env_id": "Walker2d-v5",
        "seed": args.seed,
        "timesteps": args.timesteps,
        "learning_starts": args.learning_starts,
        "batch_size": args.batch_size,
        "buffer_size": args.buffer_size,
        "discount": args.discount,
        "load_checkpoint": args.load_checkpoint,
        "active_roles": ["encoder", "decoder", "transition", "policy", "g"],
        "encoder": "identity",
        "decoder": "identity",
        "transition": "learned_auxiliary_mlp",
        "transition_gradient_transport": (
            "fixed_prediction_predictive_coding"
            if args.pc_transition
            else "autograd"
        ),
        "g_gradient_transport": (
            "fixed_prediction_predictive_coding" if args.pc_g else "autograd"
        ),
        "policy_gradient_transport": (
            "fixed_prediction_predictive_coding"
            if args.pc_policy
            else "autograd"
        ),
        "elapsed_seconds": elapsed,
        "eval_returns": returns,
        "eval_lengths": lengths,
        "mean_return": float(np.mean(returns)),
        "acceptance_threshold": args.acceptance_threshold,
        "passed": float(np.mean(returns)) >= args.acceptance_threshold,
    }
    output.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


def render_walker(args: argparse.Namespace) -> int:
    """Render a replay-free, optimizer-free deterministic deployment rollout."""
    import gymnasium as gym
    from stable_baselines3 import SAC
    from stable_baselines3.common.save_util import load_from_zip_file

    checkpoint = Path(args.checkpoint)
    if not checkpoint.exists():
        raise SystemExit(f"checkpoint does not exist: {checkpoint}")
    env = gym.make("Walker2d-v5", render_mode="rgb_array")
    _data, parameters, _pytorch_variables = load_from_zip_file(
        checkpoint, device=args.device
    )
    if "policy" not in parameters:
        raise SystemExit(f"checkpoint has no policy state: {checkpoint}")
    model = SAC("MlpPolicy", env, device=args.device, verbose=0)
    model.policy.load_state_dict(parameters["policy"])
    observation, _ = env.reset(seed=args.render_seed)
    frames: list[np.ndarray] = []
    total_return = 0.0
    for _step in range(1000):
        frame = env.render()
        if frame is not None:
            frames.append(np.asarray(frame))
        with torch.inference_mode():
            action, _ = model.predict(observation, deterministic=True)
        observation, reward, terminated, truncated, _ = env.step(action)
        total_return += float(reward)
        if terminated or truncated:
            break
    final_frame = env.render()
    if final_frame is not None:
        frames.append(np.asarray(final_frame))
    env.close()
    if not frames:
        raise SystemExit("MuJoCo renderer returned no frames")

    output = Path(args.render_output)
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        imageio.mimsave(output, frames, fps=args.fps, macro_block_size=1)
    except ValueError:
        height, width = frames[0].shape[:2]
        process = subprocess.Popen(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "rgb24",
                "-s", f"{width}x{height}", "-r", str(args.fps),
                "-i", "-", "-an", "-c:v", "libx264",
                "-pix_fmt", "yuv420p", str(output),
            ],
            stdin=subprocess.PIPE,
        )
        assert process.stdin is not None
        for frame in frames:
            process.stdin.write(np.asarray(frame, dtype=np.uint8).tobytes())
        process.stdin.close()
        if process.wait() != 0:
            raise SystemExit("ffmpeg failed to encode the Walker2d rollout")
    result = {
        "checkpoint": str(checkpoint),
        "video": str(output),
        "seed": args.render_seed,
        "frames": len(frames),
        "return": total_return,
        "terminated_early": len(frames) < 1001,
        "fps": args.fps,
        "deployment_replay": False,
        "deployment_optimizer": False,
        "deployment_autograd": False,
    }
    print(json.dumps(result, indent=2))
    return 0


def audit_local_deployment(args: argparse.Namespace) -> int:
    """Verify a replay/autograd-free five-role weight transfer numerically."""
    from stable_baselines3.common.save_util import load_from_zip_file

    _data, parameters, pytorch_variables = load_from_zip_file(
        args.checkpoint, device="cpu"
    )
    policy_state = parameters["policy"]
    transition_state = parameters["transition_role"]
    actor = local_mlp_from_state(
        policy_state,
        ["actor.latent_pi.0", "actor.latent_pi.2", "actor.mu"],
    )
    g0 = local_mlp_from_state(
        policy_state,
        ["critic.qf0.0", "critic.qf0.2", "critic.qf0.4"],
    )
    g1 = local_mlp_from_state(
        policy_state,
        ["critic.qf1.0", "critic.qf1.2", "critic.qf1.4"],
    )
    transition = local_mlp_from_state(transition_state, ["0", "2", "4"])
    temperature = float(torch.exp(pytorch_variables["log_ent_coef"]).detach())

    generator = np.random.default_rng(args.seed)
    max_action_error = 0.0
    max_g_error = 0.0
    max_transition_error = 0.0
    with torch.inference_mode():
        for _ in range(32):
            observation = generator.standard_normal(17).astype(np.float32)
            action = generator.uniform(-1.0, 1.0, 6).astype(np.float32)
            obs_tensor = torch.from_numpy(observation).reshape(1, -1)
            action_tensor = torch.from_numpy(action).reshape(1, -1)

            latent = F.relu(F.linear(obs_tensor, policy_state["actor.latent_pi.0.weight"], policy_state["actor.latent_pi.0.bias"]))
            latent = F.relu(F.linear(latent, policy_state["actor.latent_pi.2.weight"], policy_state["actor.latent_pi.2.bias"]))
            reference_action = torch.tanh(F.linear(latent, policy_state["actor.mu.weight"], policy_state["actor.mu.bias"])).numpy()[0]
            local_action = actor.forward(observation, final_tanh=True)

            critic_input = np.concatenate((observation, action))
            critic_tensor = torch.from_numpy(critic_input).reshape(1, -1)
            reference_q = []
            for prefix in ("critic.qf0", "critic.qf1"):
                hidden = F.relu(F.linear(critic_tensor, policy_state[f"{prefix}.0.weight"], policy_state[f"{prefix}.0.bias"]))
                hidden = F.relu(F.linear(hidden, policy_state[f"{prefix}.2.weight"], policy_state[f"{prefix}.2.bias"]))
                reference_q.append(float(F.linear(hidden, policy_state[f"{prefix}.4.weight"], policy_state[f"{prefix}.4.bias"])))
            reference_g = -np.asarray(reference_q) / temperature
            local_g = -np.asarray([g0.forward(critic_input)[0], g1.forward(critic_input)[0]]) / temperature

            transition_input = torch.from_numpy(critic_input).reshape(1, -1)
            reference_next = F.relu(F.linear(transition_input, transition_state["0.weight"], transition_state["0.bias"]))
            reference_next = F.relu(F.linear(reference_next, transition_state["2.weight"], transition_state["2.bias"]))
            reference_next = F.linear(reference_next, transition_state["4.weight"], transition_state["4.bias"]).numpy()[0]
            local_next = transition.forward(critic_input)

            max_action_error = max(max_action_error, float(np.max(np.abs(local_action - reference_action))))
            max_g_error = max(max_g_error, float(np.max(np.abs(local_g - reference_g))))
            max_transition_error = max(max_transition_error, float(np.max(np.abs(local_next - reference_next))))

    maximum_error = max(max_action_error, max_g_error, max_transition_error)
    result = {
        "checkpoint": args.checkpoint,
        "qat_policy_state": args.qat_policy_state,
        "samples": 32,
        "maximum_action_error": max_action_error,
        "maximum_g_error": max_g_error,
        "maximum_transition_error": max_transition_error,
        "tolerance": args.tolerance,
        "deployment_replay": False,
        "deployment_minibatch": False,
        "deployment_optimizer": False,
        "deployment_autograd": False,
        "passed": maximum_error <= args.tolerance,
    }
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


def export_hardware_artifact(args: argparse.Namespace) -> int:
    """Export the accepted five-role state, including independent twin G."""
    from stable_baselines3.common.save_util import load_from_zip_file

    _data, parameters, _variables = load_from_zip_file(args.checkpoint, device="cpu")
    policy = parameters["policy"]
    if args.qat_policy_state:
        qat_policy = torch.load(args.qat_policy_state, map_location="cpu", weights_only=True)
        policy = dict(policy)
        policy.update({f"actor.{name}": value for name, value in qat_policy.items()})
    transition = parameters["transition_role"]
    arrays: dict[str, np.ndarray] = {}

    def add_role(
        role: str,
        weights: list[torch.Tensor],
        biases: list[torch.Tensor],
        *,
        network: int | None = None,
    ) -> None:
        prefix = role if network is None else f"{role}_net{network}"
        for index, (weight, bias) in enumerate(zip(weights, biases)):
            exported_weight = weight.detach().cpu().numpy().T.astype(np.float64)
            arrays[f"{prefix}_W{index}"] = exported_weight
            arrays[f"{prefix}_b{index}"] = bias.detach().cpu().numpy().astype(np.float64)
            arrays[f"{role}_mask{index}"] = (exported_weight != 0.0).astype(np.float64)

    identity = torch.eye(17, dtype=torch.float32)
    zero17 = torch.zeros(17, dtype=torch.float32)
    add_role("encoder", [identity], [zero17])
    add_role("decoder", [identity], [zero17])
    add_role(
        "transition",
        [transition["0.weight"], transition["2.weight"], transition["4.weight"]],
        [transition["0.bias"], transition["2.bias"], transition["4.bias"]],
    )
    add_role(
        "policy",
        [
            policy["actor.latent_pi.0.weight"],
            policy["actor.latent_pi.2.weight"],
            policy["actor.mu.weight"],
        ],
        [
            policy["actor.latent_pi.0.bias"],
            policy["actor.latent_pi.2.bias"],
            policy["actor.mu.bias"],
        ],
    )
    for network in range(2):
        prefix = f"critic.qf{network}"
        weights = [policy[f"{prefix}.0.weight"], policy[f"{prefix}.2.weight"], policy[f"{prefix}.4.weight"]]
        biases = [policy[f"{prefix}.0.bias"], policy[f"{prefix}.2.bias"], policy[f"{prefix}.4.bias"]]
        add_role("value", weights, biases, network=network)
        if network == 0:
            add_role("value", weights, biases)

    roles = {
        "encoder": {"widths": [17, 17], "act_kinds": [0, 0], "networks": 1},
        "decoder": {"widths": [17, 17], "act_kinds": [0, 0], "networks": 1},
        "transition": {"widths": [23, 256, 256, 17], "act_kinds": [0, 1, 1, 0], "networks": 1},
        "policy": {"widths": [17, 256, 256, 6], "act_kinds": [0, 1, 1, 0], "networks": 1, "output_activation": "tanh"},
        "value": {"widths": [23, 256, 256, 1], "act_kinds": [0, 1, 1, 0], "networks": 2, "reduction": "minimum_q"},
    }
    meta = {
        "format": "walker2d_transferred_five_role_v1",
        "task_name": "walker2d_rl_aif_local_recovery",
        "env_id": "Walker2d-v5",
        "state_size": 17,
        "action_size": 6,
        "transition_input_size": 23,
        "hidden": 256,
        "roles": roles,
        "transfer": {
            "source_checkpoint": args.checkpoint,
            "qat_policy_state": args.qat_policy_state,
            "numeric": (
                f"q{args.q_total_bits - args.q_frac_bits - 1}.{args.q_frac_bits}"
                if args.qat_policy_state
                else "float"
            ),
            "acquisition_replay": True,
            "deployment_replay": False,
            "deployment_autograd": False,
            "candidate_lanes": 65,
            "g_networks": 2,
        },
    }
    arrays["meta_json"] = np.asarray(json.dumps(meta))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **arrays)
    result = {"artifact": str(output), "roles": roles, "arrays": len(arrays)}
    print(json.dumps(result, indent=2))
    return 0


def train_qat_policy(args: argparse.Namespace) -> int:
    """Quantization-aware transfer of the accepted actor into Q4.10."""
    import gymnasium as gym
    from stable_baselines3 import SAC
    from stable_baselines3.common.save_util import load_from_zip_file

    _data, parameters, _variables = load_from_zip_file(args.checkpoint, device="cpu")
    env = gym.make("Walker2d-v5")
    reference = SAC("MlpPolicy", env, device="cpu", verbose=0)
    reference.policy.load_state_dict(parameters["policy"])
    reference.actor.eval()
    observations: list[np.ndarray] = []
    for episode in range(args.qat_collection_episodes):
        observation, _ = env.reset(seed=args.seed + 200_000 + episode)
        for _ in range(1000):
            observations.append(np.asarray(observation, dtype=np.float32))
            with torch.inference_mode():
                action = reference.actor(torch.from_numpy(observation).reshape(1, -1)).numpy()[0]
            observation, _reward, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                break
    dataset = torch.from_numpy(np.stack(observations))
    if args.qat_extra_observations:
        extra = np.load(args.qat_extra_observations).astype(np.float32)
        if extra.ndim != 2 or extra.shape[1] != dataset.shape[1]:
            raise SystemExit("QAT extra observations have the wrong shape")
        dataset = torch.cat((dataset, torch.from_numpy(extra)), dim=0)
    with torch.inference_mode():
        targets = reference.actor(dataset).detach()

    actor = copy.deepcopy(reference.actor)
    if args.qat_initial_state:
        actor.load_state_dict(
            torch.load(args.qat_initial_state, map_location="cpu", weights_only=True)
        )
    actor.train()
    optimizer = torch.optim.Adam(actor.parameters(), lr=args.qat_learning_rate)

    scale = float(1 << args.q_frac_bits)
    q_min = -(1 << (args.q_total_bits - 1))
    q_max = (1 << (args.q_total_bits - 1)) - 1

    def fake_q(value: torch.Tensor) -> torch.Tensor:
        quantized = torch.clamp(torch.round(value * scale), q_min, q_max) / scale
        return value + (quantized - value).detach()

    def qat_linear(value: torch.Tensor, layer: nn.Linear) -> torch.Tensor:
        quantized_value = fake_q(value)
        quantized_weight = fake_q(layer.weight)
        quantized_bias = fake_q(layer.bias)
        differentiable = F.linear(quantized_value, quantized_weight, quantized_bias)
        with torch.no_grad():
            exact = F.linear(
                quantized_value.detach().double(),
                quantized_weight.detach().double(),
                quantized_bias.detach().double(),
            )
            exact = (
                torch.clamp(torch.round(exact * scale), q_min, q_max)
                / scale
            ).to(differentiable.dtype)
        return differentiable + (exact - differentiable).detach()

    def qat_forward(observation_batch: torch.Tensor) -> torch.Tensor:
        state = fake_q(observation_batch)
        first = actor.latent_pi[0]
        second = actor.latent_pi[2]
        state = F.relu(qat_linear(state, first))
        state = F.relu(qat_linear(state, second))
        mean = qat_linear(state, actor.mu)
        return fake_q(torch.tanh(mean))

    generator = torch.Generator().manual_seed(args.seed)
    for _epoch in range(args.qat_epochs):
        permutation = torch.randperm(dataset.shape[0], generator=generator)
        for start in range(0, dataset.shape[0], args.batch_size):
            indices = permutation[start:start + args.batch_size]
            prediction = qat_forward(dataset[indices])
            loss = F.mse_loss(prediction, targets[indices])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    quantized_state = {
        name: (
            torch.clamp(torch.round(value.detach() * scale), q_min, q_max)
            / scale
        )
        for name, value in actor.state_dict().items()
    }
    actor.load_state_dict(quantized_state)
    actor.eval()
    returns: list[float] = []
    lengths: list[int] = []
    for episode in range(args.eval_episodes):
        observation, _ = env.reset(seed=args.seed + 100_000 + episode)
        total_return = 0.0
        for step in range(1000):
            with torch.inference_mode():
                action = qat_forward(
                    torch.from_numpy(np.asarray(observation, dtype=np.float32)).reshape(1, -1)
                ).numpy()[0]
            observation, reward, terminated, truncated, _ = env.step(action)
            total_return += float(reward)
            if terminated or truncated:
                break
        returns.append(total_return)
        lengths.append(step + 1)
    env.close()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(quantized_state, output)
    result = {
        "checkpoint": args.checkpoint,
        "output": str(output),
        "numeric": f"q{args.q_total_bits - args.q_frac_bits - 1}.{args.q_frac_bits}_fake_quantized_every_layer",
        "collection_samples": len(observations),
        "epochs": args.qat_epochs,
        "returns": returns,
        "lengths": lengths,
        "mean_return": float(np.mean(returns)),
        "acceptance_threshold": args.acceptance_threshold,
        "passed": (
            all(length == 1000 for length in lengths)
            and float(np.mean(returns)) >= args.acceptance_threshold
        ),
    }
    output.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


def audit_q4_mac_policy(args: argparse.Namespace) -> int:
    """Evaluate the Q4.10 actor with the exact wide local-MAC arithmetic."""
    import gymnasium as gym

    if not args.qat_policy_state:
        raise SystemExit("--audit-q4-mac-policy requires --qat-policy-state")
    state = torch.load(args.qat_policy_state, map_location="cpu", weights_only=True)
    layer_names = ["latent_pi.0", "latent_pi.2", "mu"]
    layers = []
    scale_int = 1 << args.q_frac_bits
    q_min = -(1 << (args.q_total_bits - 1))
    q_max = (1 << (args.q_total_bits - 1)) - 1
    for name in layer_names:
        weight = np.rint(state[f"{name}.weight"].numpy() * scale_int).astype(np.int64)
        bias = np.rint(state[f"{name}.bias"].numpy() * scale_int).astype(np.int64)
        layers.append((weight, bias))

    tanh_limit = 4 * scale_int
    tanh_lut = np.rint(
        np.tanh(np.arange(tanh_limit + 1) / scale_int) * scale_int
    ).astype(np.int64)

    def round_shift(value: np.ndarray) -> np.ndarray:
        magnitude = np.abs(value)
        quotient = magnitude >> args.q_frac_bits
        remainder = magnitude & (scale_int - 1)
        half = scale_int >> 1
        increment = (remainder > half) | ((remainder == half) & ((quotient & 1) == 1))
        rounded = quotient + increment.astype(np.int64)
        return np.where(value < 0, -rounded, rounded)

    def forward(observation: np.ndarray) -> np.ndarray:
        activation = np.clip(np.rint(observation * scale_int), q_min, q_max).astype(np.int64)
        for index, (weight, bias) in enumerate(layers):
            wide = (weight * activation[None, :]).sum(axis=1) + (bias << args.q_frac_bits)
            activation = np.clip(round_shift(wide), q_min, q_max)
            if index + 1 < len(layers):
                activation = np.maximum(activation, 0)
        magnitude = np.minimum(np.abs(activation), tanh_limit)
        squashed = tanh_lut[magnitude] * np.where(activation < 0, -1, 1)
        return (squashed.astype(np.float32) / scale_int)

    env = gym.make("Walker2d-v5")
    returns: list[float] = []
    lengths: list[int] = []
    for episode in range(args.eval_episodes):
        observation, _ = env.reset(seed=args.seed + 100_000 + episode)
        total = 0.0
        for step in range(1000):
            observation, reward, terminated, truncated, _ = env.step(forward(observation))
            total += float(reward)
            if terminated or truncated:
                break
        returns.append(total)
        lengths.append(step + 1)
    env.close()
    result = {
        "qat_policy_state": args.qat_policy_state,
        "numeric": f"q{args.q_total_bits - args.q_frac_bits - 1}.{args.q_frac_bits}_wide_local_fanin_mac",
        "returns": returns,
        "lengths": lengths,
        "mean_return": float(np.mean(returns)),
        "acceptance_threshold": args.acceptance_threshold,
        "passed": all(length == 1000 for length in lengths)
        and float(np.mean(returns)) >= args.acceptance_threshold,
    }
    output = Path(f"{args.output}.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


def run_local_walker(args: argparse.Namespace) -> int:
    """Execute all five transferred roles with no learner or replay service."""
    import gymnasium as gym
    from stable_baselines3.common.save_util import load_from_zip_file

    _data, parameters, pytorch_variables = load_from_zip_file(
        args.checkpoint, device="cpu"
    )
    policy_state = parameters["policy"]
    if args.qat_policy_state:
        policy_state = dict(policy_state)
        qat_policy = torch.load(args.qat_policy_state, map_location="cpu", weights_only=True)
        policy_state.update({f"actor.{name}": value for name, value in qat_policy.items()})
    actor = local_mlp_from_state(
        policy_state,
        ["actor.latent_pi.0", "actor.latent_pi.2", "actor.mu"],
    )
    g_networks = [
        local_mlp_from_state(
            policy_state,
            [f"critic.qf{index}.0", f"critic.qf{index}.2", f"critic.qf{index}.4"],
        )
        for index in range(2)
    ]
    transition = local_mlp_from_state(
        parameters["transition_role"], ["0", "2", "4"]
    )
    temperature = float(torch.exp(pytorch_variables["log_ent_coef"]).detach())

    env = gym.make("Walker2d-v5")
    returns: list[float] = []
    lengths: list[int] = []
    prediction_errors: list[float] = []
    g_values: list[float] = []
    for episode in range(args.eval_episodes):
        observation, _ = env.reset(seed=args.seed + 100_000 + episode)
        total_return = 0.0
        previous_prediction: np.ndarray | None = None
        for step in range(1000):
            encoded = np.asarray(observation, dtype=np.float32)
            decoded = encoded.copy()
            if previous_prediction is not None:
                prediction_errors.append(
                    float(np.mean((encoded - previous_prediction) ** 2))
                )
            action = actor.forward(encoded, final_tanh=True).astype(np.float32)
            state_action = np.concatenate((decoded, action))
            g_values.append(
                min(
                    float(-network.forward(state_action)[0] / temperature)
                    for network in g_networks
                )
            )
            previous_prediction = transition.forward(state_action)
            observation, reward, terminated, truncated, _ = env.step(action)
            total_return += float(reward)
            if terminated or truncated:
                break
        returns.append(total_return)
        lengths.append(step + 1)
    env.close()
    result = {
        "checkpoint": args.checkpoint,
        "engine": "five_role_neuron_local_float32",
        "active_roles": ["encoder", "decoder", "transition", "policy", "g"],
        "episodes": args.eval_episodes,
        "returns": returns,
        "lengths": lengths,
        "mean_return": float(np.mean(returns)),
        "mean_transition_prediction_mse": float(np.mean(prediction_errors)),
        "mean_selected_g": float(np.mean(g_values)),
        "acceptance_threshold": args.acceptance_threshold,
        "deployment_replay": False,
        "deployment_minibatch": False,
        "deployment_optimizer": False,
        "deployment_autograd": False,
        "passed": float(np.mean(returns)) >= args.acceptance_threshold,
    }
    output = Path(f"{args.output}.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


def run_local_damage(args: argparse.Namespace) -> int:
    """Measure a persistent actuator perturbation in one uninterrupted rollout."""
    import gymnasium as gym
    import imageio.v2 as imageio
    from stable_baselines3.common.save_util import load_from_zip_file

    _data, parameters, _variables = load_from_zip_file(args.checkpoint, device="cpu")
    policy_state = parameters["policy"]
    if args.qat_policy_state:
        policy_state = dict(policy_state)
        qat_policy = torch.load(args.qat_policy_state, map_location="cpu", weights_only=True)
        policy_state.update({f"actor.{name}": value for name, value in qat_policy.items()})
    actor = local_mlp_from_state(
        policy_state,
        ["actor.latent_pi.0", "actor.latent_pi.2", "actor.mu"],
    )
    q_networks = [
        local_mlp_from_state(
            policy_state,
            [f"critic.qf{index}.0", f"critic.qf{index}.2", f"critic.qf{index}.4"],
        )
        for index in range(2)
    ]
    target_q_networks = [network.clone() for network in q_networks]
    g_weight_traces = [
        [np.zeros_like(weight) for weight in network.weights]
        for network in q_networks
    ]
    g_bias_traces = [
        [np.zeros_like(bias) for bias in network.biases]
        for network in q_networks
    ]
    transition = local_mlp_from_state(
        parameters["transition_role"], ["0", "2", "4"]
    )
    actor_weight_traces = [np.zeros_like(weight) for weight in actor.weights]
    actor_bias_traces = [np.zeros_like(bias) for bias in actor.biases]
    env = gym.make(
        "Walker2d-v5",
        terminate_when_unhealthy=False,
        max_episode_steps=args.continuous_steps,
        render_mode="rgb_array" if args.damage_render_output else None,
    )
    observation, _ = env.reset(seed=args.seed + 100_000)
    video_process: subprocess.Popen[bytes] | None = None
    if args.damage_render_output:
        video_path = Path(args.damage_render_output)
        video_path.parent.mkdir(parents=True, exist_ok=True)
        initial_frame = env.render()
        if initial_frame is None:
            raise SystemExit("MuJoCo renderer returned no frame")
        height, width = np.asarray(initial_frame).shape[:2]
        video_process = subprocess.Popen(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "rgb24",
                "-s", f"{width}x{height}",
                "-r", str(max(1.0, args.fps / args.render_stride)),
                "-i", "-", "-an", "-c:v", "libx264",
                "-pix_fmt", "yuv420p", str(video_path),
            ],
            stdin=subprocess.PIPE,
        )
    actuator_indices = [int(value) for value in args.damage_actuators.split(",")]
    rewards: list[float] = []
    observations_seen: list[np.ndarray] = []
    heights: list[float] = []
    angles: list[float] = []
    damaged = False
    previous_state_action: np.ndarray | None = None
    previous_reward = 0.0
    local_prediction_errors: list[float] = []
    prediction_error_ema = 0.1
    success_ema = 5.0
    plasticity_scale = 1.0
    captured_update: dict[str, np.ndarray] = {}

    def capture_network(prefix: str, network: LocalMLP) -> None:
        for layer_index, (weight, bias) in enumerate(
            zip(network.weights, network.biases)
        ):
            captured_update[f"{prefix}_W{layer_index}"] = weight.copy()
            captured_update[f"{prefix}_b{layer_index}"] = bias.copy()

    def infer_action(state: np.ndarray) -> np.ndarray:
        nonlocal prediction_error_ema
        action = actor.forward(state, final_tanh=True)
        if args.candidate_lanes > 1:
            radius = args.candidate_radius * float(
                np.clip(np.sqrt(prediction_error_ema / 0.1), 0.25, 4.0)
            )
            candidates = [action]
            if args.candidate_lanes >= 2 ** action.size + 1:
                for pattern in range(2 ** action.size):
                    signs = np.asarray(
                        [
                            1.0 if pattern & (1 << axis) else -1.0
                            for axis in range(action.size)
                        ],
                        dtype=action.dtype,
                    )
                    candidates.append(
                        np.clip(action + radius * signs, -1.0, 1.0)
                    )
            else:
                direction = 0
                while len(candidates) + 1 < args.candidate_lanes:
                    axis = direction % action.size
                    magnitude = 1.0 + direction // action.size
                    offset = np.zeros_like(action)
                    offset[axis] = radius * magnitude
                    candidates.append(np.clip(action + offset, -1.0, 1.0))
                    candidates.append(np.clip(action - offset, -1.0, 1.0))
                    direction += 1
            candidates = candidates[:args.candidate_lanes]
            scores = [
                min(
                    float(network.forward(np.concatenate((state, candidate)))[0])
                    for network in q_networks
                )
                for candidate in candidates
            ]
            action = candidates[int(np.argmax(scores))]
        for _ in range(args.action_inference_steps):
            state_action = np.concatenate((state, action))
            caches = [network.forward_cache(state_action) for network in q_networks]
            selected = int(np.argmin([float(cache[0][0]) for cache in caches]))
            output, activations, preactivations = caches[selected]
            _weight_gradients, _bias_gradients, input_error = q_networks[
                selected
            ].local_gradients(-np.ones_like(output), activations, preactivations)
            action -= args.action_inference_lr * input_error[-action.size:]
            action = np.clip(action, -1.0, 1.0)
        return action

    for step in range(args.continuous_steps):
        if video_process is not None and step % args.render_stride == 0:
            frame = env.render()
            if frame is not None and video_process.stdin is not None:
                video_process.stdin.write(
                    np.asarray(frame, dtype=np.uint8).tobytes()
                )
        if step == args.damage_step:
            env.unwrapped.model.actuator_gear[actuator_indices] *= args.damage_scale
            damaged = True
        env.unwrapped.data.qfrc_applied[:] = 0.0
        if args.push_step <= step < args.push_step + args.push_duration:
            env.unwrapped.data.qfrc_applied[0] = args.push_force
        encoded = np.asarray(observation, dtype=np.float32)
        if args.save_observations:
            observations_seen.append(encoded.copy())
        if args.online_local_adaptation and previous_state_action is not None:
            capture_this_update = (
                bool(args.capture_local_update)
                and step == args.capture_update_step
            )
            if capture_this_update:
                captured_update["step"] = np.asarray(step, dtype=np.int64)
                captured_update["encoded"] = encoded.copy()
                captured_update["previous_state_action"] = previous_state_action.copy()
                captured_update["previous_reward"] = np.asarray(previous_reward)
                captured_update["plasticity_scale"] = np.asarray(plasticity_scale)
                captured_update["prediction_error_ema_pre"] = np.asarray(prediction_error_ema)
                capture_network("transition_pre", transition)
                capture_network("actor_pre", actor)
                for network_index, network in enumerate(q_networks):
                    capture_network(f"g{network_index}_pre", network)
                    capture_network(f"target_g{network_index}_pre", target_q_networks[network_index])
                    for layer_index in range(len(network.weights)):
                        captured_update[f"g{network_index}_trace_W{layer_index}_pre"] = g_weight_traces[network_index][layer_index].copy()
                        captured_update[f"g{network_index}_trace_b{layer_index}_pre"] = g_bias_traces[network_index][layer_index].copy()
                for layer_index in range(len(actor.weights)):
                    captured_update[f"actor_trace_W{layer_index}_pre"] = actor_weight_traces[layer_index].copy()
                    captured_update[f"actor_trace_b{layer_index}_pre"] = actor_bias_traces[layer_index].copy()
            _prediction, prediction_mse = transition.supervised_step(
                previous_state_action, encoded, args.transition_local_lr
            )
            local_prediction_errors.append(prediction_mse)
            prediction_error_ema = (
                0.99 * prediction_error_ema + 0.01 * prediction_mse
            )

            next_action = actor.forward(encoded, final_tanh=True)
            next_state_action = np.concatenate((encoded, next_action))
            continuation = min(
                float(network.forward(next_state_action)[0])
                for network in target_q_networks
            )
            target_q = np.asarray(
                [previous_reward + args.discount * continuation], dtype=np.float32
            )
            if capture_this_update:
                captured_update["transition_prediction"] = _prediction.copy()
                captured_update["transition_prediction_mse"] = np.asarray(prediction_mse)
                captured_update["next_action"] = next_action.copy()
                captured_update["continuation"] = np.asarray(continuation)
                captured_update["target_q"] = target_q.copy()
            for network_index, network in enumerate(q_networks):
                if args.g_eligibility:
                    q_value, q_activations, q_preactivations = network.forward_cache(
                        previous_state_action
                    )
                    q_gradients = network.local_gradients(
                        np.ones_like(q_value), q_activations, q_preactivations
                    )
                    td_error = float(target_q[0] - q_value[0])
                    for layer_index in range(len(network.weights)):
                        g_weight_traces[network_index][layer_index] *= (
                            args.g_eligibility_decay
                        )
                        g_weight_traces[network_index][layer_index] += q_gradients[0][
                            layer_index
                        ]
                        g_bias_traces[network_index][layer_index] *= (
                            args.g_eligibility_decay
                        )
                        g_bias_traces[network_index][layer_index] += q_gradients[1][
                            layer_index
                        ]
                    network.apply_gradients(
                        [
                            -td_error * trace
                            for trace in g_weight_traces[network_index]
                        ],
                        [
                            -td_error * trace
                            for trace in g_bias_traces[network_index]
                        ],
                        args.g_local_lr * plasticity_scale,
                        clip=args.eligibility_clip,
                    )
                else:
                    network.supervised_step(
                        previous_state_action,
                        target_q,
                        args.g_local_lr * plasticity_scale,
                    )
            for target_network, network in zip(target_q_networks, q_networks):
                target_network.polyak_from(network, args.target_local_rate)

            policy_action, actor_activations, actor_preactivations = actor.forward_cache(
                encoded, final_tanh=True
            )
            policy_input = np.concatenate((encoded, policy_action))
            q_outputs_and_caches = [
                network.forward_cache(policy_input) for network in q_networks
            ]
            selected = int(
                np.argmin([float(cache[0][0]) for cache in q_outputs_and_caches])
            )
            selected_output, q_activations, q_preactivations = q_outputs_and_caches[selected]
            _q_w, _q_b, q_input_error = q_networks[selected].local_gradients(
                -np.ones_like(selected_output), q_activations, q_preactivations
            )
            action_error = q_input_error[-policy_action.size:]
            actor_gradients = actor.local_gradients(
                action_error,
                actor_activations,
                actor_preactivations,
                final_tanh=True,
            )
            for index in range(len(actor.weights)):
                actor_weight_traces[index] *= args.eligibility_decay
                actor_weight_traces[index] += actor_gradients[0][index]
                actor_bias_traces[index] *= args.eligibility_decay
                actor_bias_traces[index] += actor_gradients[1][index]
            actor.apply_gradients(
                actor_weight_traces,
                actor_bias_traces,
                args.policy_local_lr,
                clip=args.eligibility_clip,
            )
            if capture_this_update:
                capture_network("transition_post", transition)
                capture_network("actor_post", actor)
                for network_index, network in enumerate(q_networks):
                    capture_network(f"g{network_index}_post", network)
                    capture_network(f"target_g{network_index}_post", target_q_networks[network_index])
                    for layer_index in range(len(network.weights)):
                        captured_update[f"g{network_index}_trace_W{layer_index}_post"] = g_weight_traces[network_index][layer_index].copy()
                        captured_update[f"g{network_index}_trace_b{layer_index}_post"] = g_bias_traces[network_index][layer_index].copy()
                for layer_index in range(len(actor.weights)):
                    captured_update[f"actor_trace_W{layer_index}_post"] = actor_weight_traces[layer_index].copy()
                    captured_update[f"actor_trace_b{layer_index}_post"] = actor_bias_traces[layer_index].copy()

        policy_action = actor.forward(encoded, final_tanh=True)
        action = infer_action(encoded).astype(np.float32)
        if args.online_local_adaptation and previous_state_action is not None and capture_this_update:
            captured_update["policy_action_before_imitation"] = policy_action.copy()
            captured_update["inferred_action"] = action.copy()
            captured_update["prediction_error_ema_post"] = np.asarray(prediction_error_ema)
        if args.online_local_adaptation and args.policy_imitation_lr > 0.0:
            actor.supervised_step(
                encoded,
                action,
                args.policy_imitation_lr * plasticity_scale,
                final_tanh=True,
            )
        if args.online_local_adaptation and previous_state_action is not None and capture_this_update:
            capture_network("actor_final_post", actor)
        previous_state_action = np.concatenate((encoded, action))
        observation, reward, terminated, truncated, _ = env.step(action)
        previous_reward = float(reward)
        success_ema = (
            args.success_decay * success_ema
            + (1.0 - args.success_decay) * previous_reward
        )
        plasticity_scale = float(
            args.minimum_plasticity
            + (1.0 - args.minimum_plasticity)
            / (
                1.0
                + np.exp(
                    np.clip(
                        args.success_plasticity_gain
                        * (success_ema - args.recovery_reward_per_step),
                        -30.0,
                        30.0,
                    )
                )
            )
        )
        rewards.append(float(reward))
        heights.append(float(observation[0]))
        angles.append(float(observation[1]))
        if terminated or truncated:
            break
    env.close()
    if args.save_observations:
        observation_path = Path(args.save_observations)
        observation_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(observation_path, np.stack(observations_seen))
    if args.capture_local_update:
        if not captured_update:
            raise SystemExit(
                f"capture step {args.capture_update_step} was not reached"
            )
        capture_path = Path(args.capture_local_update)
        capture_path.parent.mkdir(parents=True, exist_ok=True)
        captured_update["meta_json"] = np.asarray(
            json.dumps(
                {
                    "format": "walker2d_local_update_vector_v1",
                    "checkpoint": args.checkpoint,
                    "qat_policy_state": args.qat_policy_state,
                    "q_total_bits": args.q_total_bits,
                    "q_frac_bits": args.q_frac_bits,
                    "transition_local_lr": args.transition_local_lr,
                    "g_local_lr": args.g_local_lr,
                    "policy_local_lr": args.policy_local_lr,
                    "policy_imitation_lr": args.policy_imitation_lr,
                    "target_local_rate": args.target_local_rate,
                    "eligibility_decay": args.eligibility_decay,
                    "g_eligibility_decay": args.g_eligibility_decay,
                    "candidate_lanes": args.candidate_lanes,
                    "candidate_radius": args.candidate_radius,
                }
            )
        )
        np.savez_compressed(capture_path, **captured_update)
    if video_process is not None:
        assert video_process.stdin is not None
        video_process.stdin.close()
        if video_process.wait() != 0:
            raise SystemExit("ffmpeg failed to encode local recovery rollout")

    window = min(args.recovery_window, args.damage_step, len(rewards) - args.damage_step)
    clean_mean = float(np.mean(rewards[args.damage_step - window:args.damage_step]))
    damaged_mean = float(np.mean(rewards[args.damage_step:args.damage_step + window]))
    tail_mean = float(np.mean(rewards[-window:]))
    rolling = np.convolve(
        np.asarray(rewards, dtype=np.float64),
        np.ones(window, dtype=np.float64) / window,
        mode="valid",
    )
    post_damage_rolling = rolling[max(0, args.damage_step - window + 1):]
    failure_indices = np.flatnonzero(
        post_damage_rolling < args.recovery_reward_per_step
    )
    failure_step = (
        int(args.damage_step + failure_indices[0])
        if failure_indices.size
        else None
    )
    recovery_step = None
    stable_recovery_step = None
    if failure_indices.size:
        first_failure = int(failure_indices[0])
        sustained = max(1, args.recovery_sustain_windows)
        for index in range(first_failure + 1, len(post_damage_rolling) - sustained + 1):
            if np.all(
                post_damage_rolling[index:index + sustained]
                >= args.recovery_reward_per_step
            ):
                recovery_step = int(args.damage_step + index)
                break
        for index in range(first_failure + 1, len(post_damage_rolling)):
            if np.all(
                post_damage_rolling[index:] >= args.recovery_reward_per_step
            ):
                stable_recovery_step = int(args.damage_step + index)
                break
    result = {
        "checkpoint": args.checkpoint,
        "engine": "five_role_neuron_local_float32",
        "steps_completed": len(rewards),
        "damage_step": args.damage_step,
        "damage_actuators": actuator_indices,
        "damage_scale": args.damage_scale,
        "damage_applied": damaged,
        "push_step": args.push_step,
        "push_duration": args.push_duration,
        "push_force": args.push_force,
        "window_steps": window,
        "clean_reward_per_step": clean_mean,
        "immediate_damaged_reward_per_step": damaged_mean,
        "tail_reward_per_step": tail_mean,
        "minimum_post_damage_rolling_reward": float(np.min(post_damage_rolling)),
        "maximum_post_failure_rolling_reward": (
            float(np.max(post_damage_rolling[int(failure_indices[0]) + 1:]))
            if failure_indices.size and int(failure_indices[0]) + 1 < len(post_damage_rolling)
            else None
        ),
        "recovery_reward_per_step": args.recovery_reward_per_step,
        "failure_step": failure_step,
        "transient_recovery_step": recovery_step,
        "stable_recovery_step": stable_recovery_step,
        "strict_recovery_passed": (
            failure_step is not None and stable_recovery_step is not None
        ),
        "video": args.damage_render_output,
        "video_continuous": bool(args.damage_render_output),
        "render_stride": args.render_stride if args.damage_render_output else None,
        "minimum_height": float(np.min(heights)),
        "maximum_absolute_torso_angle": float(np.max(np.abs(angles))),
        "continuous_single_reset": True,
        "post_damage_reset": False,
        "online_adaptation": args.online_local_adaptation,
        "transition_local_lr": args.transition_local_lr,
        "g_local_lr": args.g_local_lr,
        "policy_local_lr": args.policy_local_lr,
        "action_inference_steps": args.action_inference_steps,
        "action_inference_lr": args.action_inference_lr,
        "policy_imitation_lr": args.policy_imitation_lr,
        "candidate_lanes": args.candidate_lanes,
        "candidate_radius": args.candidate_radius,
        "precision_signal": "transition_prediction_error_ema",
        "success_state": "exponential_reward_state",
        "success_decay": args.success_decay,
        "minimum_plasticity": args.minimum_plasticity,
        "final_success_ema": success_ema,
        "final_plasticity_scale": plasticity_scale,
        "mode": (
            "moravec_hardware_augmented"
            if args.candidate_lanes > 1
            else "algorithm1_bootstrapped_g"
        ),
        "eligibility_decay": args.eligibility_decay,
        "g_eligibility": args.g_eligibility,
        "g_eligibility_decay": args.g_eligibility_decay,
        "mean_online_prediction_mse": (
            float(np.mean(local_prediction_errors))
            if local_prediction_errors
            else None
        ),
    }
    output = Path(f"{args.output}.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0


def audit_local_update_vector(args: argparse.Namespace) -> int:
    """Independently replay every state change in one captured online update."""
    with np.load(args.audit_local_update_vector, allow_pickle=False) as source:
        data = {name: np.asarray(source[name]).copy() for name in source.files}
    meta = json.loads(str(data["meta_json"]))

    def network(prefix: str) -> LocalMLP:
        weights, biases, layer = [], [], 0
        while f"{prefix}_W{layer}" in data:
            weights.append(data[f"{prefix}_W{layer}"].copy())
            biases.append(data[f"{prefix}_b{layer}"].copy())
            layer += 1
        return LocalMLP(weights, biases)

    transition = network("transition_pre")
    actor = network("actor_pre")
    gs = [network(f"g{i}_pre") for i in range(2)]
    targets = [network(f"target_g{i}_pre") for i in range(2)]
    state_action = data["previous_state_action"]
    encoded = data["encoded"]
    prediction, prediction_mse = transition.supervised_step(
        state_action, encoded, float(meta["transition_local_lr"])
    )
    next_action = actor.forward(encoded, final_tanh=True)
    continuation = min(
        float(target.forward(np.concatenate((encoded, next_action)))[0])
        for target in targets
    )
    target_q = np.asarray(
        [float(data["previous_reward"]) + args.discount * continuation],
        dtype=np.float32,
    )
    trace_results: dict[str, np.ndarray] = {}
    for net_index, current in enumerate(gs):
        value, activations, preactivations = current.forward_cache(state_action)
        gradients = current.local_gradients(
            np.ones_like(value), activations, preactivations
        )
        td_error = float(target_q[0] - value[0])
        weight_traces, bias_traces = [], []
        for layer in range(len(current.weights)):
            weight_trace = (
                float(meta["g_eligibility_decay"])
                * data[f"g{net_index}_trace_W{layer}_pre"]
                + gradients[0][layer]
            )
            bias_trace = (
                float(meta["g_eligibility_decay"])
                * data[f"g{net_index}_trace_b{layer}_pre"]
                + gradients[1][layer]
            )
            weight_traces.append(weight_trace)
            bias_traces.append(bias_trace)
            trace_results[f"g{net_index}_trace_W{layer}"] = weight_trace
            trace_results[f"g{net_index}_trace_b{layer}"] = bias_trace
        current.apply_gradients(
            [-td_error * trace for trace in weight_traces],
            [-td_error * trace for trace in bias_traces],
            float(meta["g_local_lr"]) * float(data["plasticity_scale"]),
            clip=args.eligibility_clip,
        )
        targets[net_index].polyak_from(current, float(meta["target_local_rate"]))

    action, actor_activations, actor_preactivations = actor.forward_cache(
        encoded, final_tanh=True
    )
    actor_input = np.concatenate((encoded, action))
    g_caches = [current.forward_cache(actor_input) for current in gs]
    selected = int(np.argmin([float(cache[0][0]) for cache in g_caches]))
    g_output, g_activations, g_preactivations = g_caches[selected]
    _gw, _gb, g_input_error = gs[selected].local_gradients(
        -np.ones_like(g_output), g_activations, g_preactivations
    )
    actor_gradients = actor.local_gradients(
        g_input_error[-action.size:],
        actor_activations,
        actor_preactivations,
        final_tanh=True,
    )
    actor_weight_traces, actor_bias_traces = [], []
    for layer in range(len(actor.weights)):
        weight_trace = (
            float(meta["eligibility_decay"])
            * data[f"actor_trace_W{layer}_pre"]
            + actor_gradients[0][layer]
        )
        bias_trace = (
            float(meta["eligibility_decay"])
            * data[f"actor_trace_b{layer}_pre"]
            + actor_gradients[1][layer]
        )
        actor_weight_traces.append(weight_trace)
        actor_bias_traces.append(bias_trace)
        trace_results[f"actor_trace_W{layer}"] = weight_trace
        trace_results[f"actor_trace_b{layer}"] = bias_trace
    actor.apply_gradients(
        actor_weight_traces,
        actor_bias_traces,
        float(meta["policy_local_lr"]),
        clip=args.eligibility_clip,
    )

    policy_action = actor.forward_cache(encoded, final_tanh=True)[0]
    radius = float(meta["candidate_radius"]) * float(
        np.clip(
            np.sqrt(float(data["prediction_error_ema_post"]) / 0.1),
            0.25,
            4.0,
        )
    )
    candidates = [policy_action]
    action_size = policy_action.size
    for pattern in range(2 ** action_size):
        signs = np.asarray(
            [1.0 if pattern & (1 << axis) else -1.0 for axis in range(action_size)],
            dtype=policy_action.dtype,
        )
        candidates.append(np.clip(policy_action + radius * signs, -1.0, 1.0))
    candidates = candidates[: int(meta["candidate_lanes"])]
    scores = [
        min(
            float(current.forward(np.concatenate((encoded, candidate)))[0])
            for current in gs
        )
        for candidate in candidates
    ]
    inferred_action = candidates[int(np.argmax(scores))].astype(np.float32)
    actor_before_imitation = actor.clone()
    actor.supervised_step(
        encoded,
        inferred_action,
        float(meta["policy_imitation_lr"]) * float(data["plasticity_scale"]),
        final_tanh=True,
    )

    errors = {
        "prediction": float(np.max(np.abs(prediction - data["transition_prediction"]))),
        "prediction_mse": abs(prediction_mse - float(data["transition_prediction_mse"])),
        "next_action": float(np.max(np.abs(next_action - data["next_action"]))),
        "continuation": abs(continuation - float(data["continuation"])),
        "target_q": float(np.max(np.abs(target_q - data["target_q"]))),
        "policy_action_before_imitation": float(np.max(np.abs(policy_action - data["policy_action_before_imitation"]))),
        "inferred_action": float(np.max(np.abs(inferred_action - data["inferred_action"]))),
    }

    def compare(prefix: str, current: LocalMLP) -> None:
        for layer, (weight, bias) in enumerate(zip(current.weights, current.biases)):
            errors[f"{prefix}_W{layer}"] = float(np.max(np.abs(weight - data[f"{prefix}_W{layer}"])))
            errors[f"{prefix}_b{layer}"] = float(np.max(np.abs(bias - data[f"{prefix}_b{layer}"])))

    compare("transition_post", transition)
    compare("actor_post", actor_before_imitation)
    compare("actor_final_post", actor)
    for net_index in range(2):
        compare(f"g{net_index}_post", gs[net_index])
        compare(f"target_g{net_index}_post", targets[net_index])
    for name, value in trace_results.items():
        errors[name] = float(np.max(np.abs(value - data[f"{name}_post"])))
    maximum_error = max(errors.values())
    result = {
        "capture": args.audit_local_update_vector,
        "step": int(data["step"]),
        "states_compared": len(errors),
        "maximum_error": maximum_error,
        "tolerance": args.tolerance,
        "passed": maximum_error <= args.tolerance,
        "errors": errors,
    }
    output = Path(args.output).with_suffix(".json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


def audit_fixed_local_update_vector(args: argparse.Namespace) -> int:
    """Run the complete captured adaptive tick with hardware-shaped integers."""
    with np.load(args.audit_fixed_local_update_vector, allow_pickle=False) as source:
        data = {name: np.asarray(source[name]).copy() for name in source.files}
    meta = json.loads(str(data["meta_json"]))
    scale = 1 << 16

    def local_network(prefix: str) -> LocalMLP:
        weights, biases, layer = [], [], 0
        while f"{prefix}_W{layer}" in data:
            weights.append(data[f"{prefix}_W{layer}"].copy())
            biases.append(data[f"{prefix}_b{layer}"].copy())
            layer += 1
        return LocalMLP(weights, biases)

    def fixed_network(prefix: str) -> FixedLocalMLP:
        return FixedLocalMLP.from_local(local_network(prefix))

    transition = fixed_network("transition_pre")
    actor = fixed_network("actor_pre")
    gs = [fixed_network(f"g{i}_pre") for i in range(2)]
    targets = [fixed_network(f"target_g{i}_pre") for i in range(2)]
    encoded_q = actor.quantize(data["encoded"])
    state_action_q = transition.quantize(data["previous_state_action"])
    prediction_q, prediction_mse = transition.supervised_step(
        state_action_q, encoded_q, float(meta["transition_local_lr"])
    )
    next_action_q = actor.forward_cache(encoded_q, final_tanh=True)[0]
    next_state_action_q = np.concatenate((encoded_q, next_action_q))
    continuations_q = [target.forward_cache(next_state_action_q)[0][0] for target in targets]
    continuation_q = int(min(continuations_q))
    reward_q = int(actor.quantize(float(data["previous_reward"])))
    discount_q = int(actor.quantize(args.discount))
    target_q = int(actor.saturate(reward_q + actor.multiply(continuation_q, discount_q)))

    decay_q = int(actor.quantize(float(meta["g_eligibility_decay"])))
    trace_results: dict[str, np.ndarray] = {}
    for net_index, current in enumerate(gs):
        value_q, activations, preactivations = current.forward_cache(state_action_q)
        gradients = current.local_gradients(
            np.full_like(value_q, scale), activations, preactivations
        )
        td_error_q = int(current.saturate(target_q - int(value_q[0])))
        weight_traces, bias_traces = [], []
        for layer in range(len(current.weight_accumulators)):
            pre_weight_trace = current.quantize_gradient(data[f"g{net_index}_trace_W{layer}_pre"])
            pre_bias_trace = current.quantize_gradient(data[f"g{net_index}_trace_b{layer}_pre"])
            weight_trace = current.saturate_gradient(
                fixed_round_shift(pre_weight_trace * decay_q, 16) + gradients[0][layer]
            )
            bias_trace = current.saturate_gradient(
                fixed_round_shift(pre_bias_trace * decay_q, 16) + gradients[1][layer]
            )
            weight_traces.append(weight_trace)
            bias_traces.append(bias_trace)
            trace_results[f"g{net_index}_trace_W{layer}"] = weight_trace
            trace_results[f"g{net_index}_trace_b{layer}"] = bias_trace
        current.apply_gradients(
            weight_traces,
            bias_traces,
            float(meta["g_local_lr"]) * float(data["plasticity_scale"]),
            modulation=-td_error_q / scale,
            clip=args.eligibility_clip,
        )
        targets[net_index].polyak_from(current, float(meta["target_local_rate"]))

    action_q, actor_activations, actor_preactivations = actor.forward_cache(
        encoded_q, final_tanh=True
    )
    policy_input_q = np.concatenate((encoded_q, action_q))
    g_caches = [current.forward_cache(policy_input_q) for current in gs]
    selected = int(np.argmin([int(cache[0][0]) for cache in g_caches]))
    g_output, g_activations, g_preactivations = g_caches[selected]
    _gw, _gb, g_input_error = gs[selected].local_gradients(
        np.full_like(g_output, -scale), g_activations, g_preactivations
    )
    actor_gradients = actor.local_gradients(
        g_input_error[-action_q.size:],
        actor_activations,
        actor_preactivations,
        final_tanh=True,
    )
    actor_decay_q = int(actor.quantize(float(meta["eligibility_decay"])))
    actor_weight_traces, actor_bias_traces = [], []
    for layer in range(len(actor.weight_accumulators)):
        weight_trace = actor.saturate_gradient(
            fixed_round_shift(
                actor.quantize_gradient(data[f"actor_trace_W{layer}_pre"])
                * actor_decay_q,
                16,
            )
            + actor_gradients[0][layer]
        )
        bias_trace = actor.saturate_gradient(
            fixed_round_shift(
                actor.quantize_gradient(data[f"actor_trace_b{layer}_pre"])
                * actor_decay_q,
                16,
            )
            + actor_gradients[1][layer]
        )
        actor_weight_traces.append(weight_trace)
        actor_bias_traces.append(bias_trace)
        trace_results[f"actor_trace_W{layer}"] = weight_trace
        trace_results[f"actor_trace_b{layer}"] = bias_trace
    actor.apply_gradients(
        actor_weight_traces,
        actor_bias_traces,
        float(meta["policy_local_lr"]),
        clip=args.eligibility_clip,
    )

    policy_action_q = actor.forward_cache(encoded_q, final_tanh=True)[0]
    radius = float(meta["candidate_radius"]) * float(
        np.clip(
            np.sqrt(float(data["prediction_error_ema_post"]) / 0.1),
            0.25,
            4.0,
        )
    )
    radius_q = int(actor.quantize(radius))
    candidates_q = [policy_action_q]
    for pattern in range(2 ** policy_action_q.size):
        signs = np.asarray(
            [1 if pattern & (1 << axis) else -1 for axis in range(policy_action_q.size)],
            dtype=np.int64,
        )
        candidates_q.append(
            np.clip(policy_action_q + radius_q * signs, -scale, scale)
        )
    candidates_q = candidates_q[: int(meta["candidate_lanes"])]
    scores_q = [
        min(
            int(current.forward_cache(np.concatenate((encoded_q, candidate)))[0][0])
            for current in gs
        )
        for candidate in candidates_q
    ]
    inferred_action_q = candidates_q[int(np.argmax(scores_q))]
    actor.supervised_step(
        encoded_q,
        inferred_action_q,
        float(meta["policy_imitation_lr"]) * float(data["plasticity_scale"]),
        final_tanh=True,
    )

    errors: dict[str, int] = {
        "prediction": int(np.max(np.abs(prediction_q - transition.quantize(data["transition_prediction"])))),
        "next_action": int(np.max(np.abs(next_action_q - actor.quantize(data["next_action"])))),
        "continuation": abs(continuation_q - int(actor.quantize(float(data["continuation"])))),
        "target_q": abs(target_q - int(actor.quantize(data["target_q"])[0])),
        "policy_action_before_imitation": int(np.max(np.abs(policy_action_q - actor.quantize(data["policy_action_before_imitation"])))),
        "inferred_action": int(np.max(np.abs(inferred_action_q - actor.quantize(data["inferred_action"])))),
    }
    fixed_arrays: dict[str, np.ndarray] = {
        "prediction_q": prediction_q,
        "next_action_q": next_action_q,
        "target_q": np.asarray(target_q, dtype=np.int64),
        "policy_action_q": policy_action_q,
        "inferred_action_q": inferred_action_q,
    }

    def compare(prefix: str, current: FixedLocalMLP) -> None:
        for layer, (weight, bias) in enumerate(
            zip(current.visible_weights(), current.visible_biases())
        ):
            expected_weight = current.quantize(data[f"{prefix}_W{layer}"])
            expected_bias = current.quantize(data[f"{prefix}_b{layer}"])
            errors[f"{prefix}_W{layer}"] = int(np.max(np.abs(weight - expected_weight)))
            errors[f"{prefix}_b{layer}"] = int(np.max(np.abs(bias - expected_bias)))
            fixed_arrays[f"{prefix}_W{layer}_q"] = weight
            fixed_arrays[f"{prefix}_b{layer}_q"] = bias

    compare("transition_post", transition)
    compare("actor_final_post", actor)
    for net_index in range(2):
        compare(f"g{net_index}_post", gs[net_index])
        compare(f"target_g{net_index}_post", targets[net_index])
    for name, value in trace_results.items():
        expected = actor.quantize_gradient(data[f"{name}_post"])
        errors[name] = int(np.max(np.abs(value - expected)))
        fixed_arrays[f"{name}_q"] = value
    maximum_error = max(errors.values())
    result = {
        "capture": args.audit_fixed_local_update_vector,
        "step": int(data["step"]),
        "numeric": "q7.16_visible_q32_synapse_accumulator_q30_rates",
        "states_compared": len(errors),
        "maximum_error_lsb": maximum_error,
        "maximum_error_real": maximum_error / scale,
        "acceptance_lsb": args.fixed_update_tolerance_lsb,
        "passed": maximum_error <= args.fixed_update_tolerance_lsb,
        "errors_lsb": errors,
    }
    output = Path(args.output)
    output.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    fixed_arrays["meta_json"] = np.asarray(json.dumps(result))
    np.savez_compressed(output.with_suffix(".npz"), **fixed_arrays)
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


def run_fixed_local_damage(args: argparse.Namespace) -> int:
    """Run the uninterrupted recovery protocol in the bit-true local engine."""
    import gymnasium as gym
    from stable_baselines3.common.save_util import load_from_zip_file

    _data, parameters, _variables = load_from_zip_file(args.checkpoint, device="cpu")
    policy_state = dict(parameters["policy"])
    if args.qat_policy_state:
        qat_policy = torch.load(args.qat_policy_state, map_location="cpu", weights_only=True)
        policy_state.update({f"actor.{name}": value for name, value in qat_policy.items()})

    def fixed_from_state(
        state: dict[str, torch.Tensor],
        names: list[str],
        *,
        actor_format: bool = False,
    ) -> FixedLocalMLP:
        return FixedLocalMLP.from_local(
            local_mlp_from_state(state, names),
            frac_bits=(args.fixed_actor_frac_bits if actor_format else args.fixed_frac_bits),
            total_bits=(args.fixed_actor_total_bits if actor_format else args.fixed_total_bits),
            gradient_bits=(args.fixed_actor_gradient_bits if actor_format else args.fixed_gradient_bits),
        )

    actor = fixed_from_state(
        policy_state,
        ["actor.latent_pi.0", "actor.latent_pi.2", "actor.mu"],
        actor_format=True,
    )
    gs = [
        fixed_from_state(
            policy_state,
            [f"critic.qf{i}.0", f"critic.qf{i}.2", f"critic.qf{i}.4"],
        )
        for i in range(2)
    ]
    targets = [network.clone() for network in gs]
    transition = fixed_from_state(parameters["transition_role"], ["0", "2", "4"])
    g_weight_traces = [
        [np.zeros_like(value, dtype=np.int64) for value in network.visible_weights()]
        for network in gs
    ]
    g_bias_traces = [
        [np.zeros_like(value, dtype=np.int64) for value in network.visible_biases()]
        for network in gs
    ]
    actor_weight_traces = [
        np.zeros_like(value, dtype=np.int64) for value in actor.visible_weights()
    ]
    actor_bias_traces = [
        np.zeros_like(value, dtype=np.int64) for value in actor.visible_biases()
    ]
    actor_scale = 1 << actor.frac_bits
    role_scale = 1 << gs[0].frac_bits
    decay_q = int(gs[0].quantize(args.g_eligibility_decay))
    actor_decay_q = int(actor.quantize(args.eligibility_decay))
    discount_q = int(gs[0].quantize(args.discount))
    env = gym.make(
        "Walker2d-v5",
        terminate_when_unhealthy=False,
        max_episode_steps=args.continuous_steps,
    )
    observation, _ = env.reset(seed=args.seed + 100_000)
    actuator_indices = [int(value) for value in args.damage_actuators.split(",")]
    previous_state_action_q: np.ndarray | None = None
    previous_reward = 0.0
    prediction_error_ema = 0.1
    success_ema = 5.0
    plasticity_scale = 1.0
    rewards, heights, angles = [], [], []
    captured: dict[str, np.ndarray] = {}

    def capture_fixed_network(prefix: str, network: FixedLocalMLP) -> None:
        for layer, (weight_acc, bias_acc, weight, bias) in enumerate(
            zip(
                network.weight_accumulators,
                network.bias_accumulators,
                network.visible_weights(),
                network.visible_biases(),
            )
        ):
            captured[f"{prefix}_Wacc{layer}"] = weight_acc.copy()
            captured[f"{prefix}_bacc{layer}"] = bias_acc.copy()
            captured[f"{prefix}_W{layer}"] = weight.copy()
            captured[f"{prefix}_b{layer}"] = bias.copy()

    for step in range(args.continuous_steps):
        capture_this = bool(args.capture_local_update) and step == args.capture_update_step
        if step == args.damage_step:
            env.unwrapped.model.actuator_gear[actuator_indices] *= args.damage_scale
        env.unwrapped.data.qfrc_applied[:] = 0.0
        if args.push_step <= step < args.push_step + args.push_duration:
            env.unwrapped.data.qfrc_applied[0] = args.push_force
        encoded = np.asarray(observation, dtype=np.float64)
        encoded_q = actor.quantize(encoded)
        if previous_state_action_q is not None:
            if capture_this:
                captured["step"] = np.asarray(step, dtype=np.int64)
                captured["encoded_actor_q"] = encoded_q.copy()
                captured["encoded_role_q"] = transition.quantize(encoded)
                captured["previous_state_action_q"] = previous_state_action_q.copy()
                captured["previous_reward"] = np.asarray(previous_reward)
                captured["plasticity_scale"] = np.asarray(plasticity_scale)
                captured["prediction_error_ema_pre"] = np.asarray(prediction_error_ema)
                capture_fixed_network("transition_pre", transition)
                capture_fixed_network("actor_pre", actor)
                for net_index in range(2):
                    capture_fixed_network(f"g{net_index}_pre", gs[net_index])
                    capture_fixed_network(f"target_g{net_index}_pre", targets[net_index])
                    for layer in range(len(gs[net_index].weight_accumulators)):
                        captured[f"g{net_index}_trace_W{layer}_pre"] = g_weight_traces[net_index][layer].copy()
                        captured[f"g{net_index}_trace_b{layer}_pre"] = g_bias_traces[net_index][layer].copy()
                for layer in range(len(actor.weight_accumulators)):
                    captured[f"actor_trace_W{layer}_pre"] = actor_weight_traces[layer].copy()
                    captured[f"actor_trace_b{layer}_pre"] = actor_bias_traces[layer].copy()
            prediction_q, prediction_mse = transition.supervised_step(
                previous_state_action_q,
                transition.quantize(encoded),
                args.transition_local_lr,
            )
            prediction_error_ema = 0.99 * prediction_error_ema + 0.01 * prediction_mse
            next_action_q = actor.forward_cache(encoded_q, final_tanh=True)[0]
            next_state_action_q = gs[0].quantize(
                np.concatenate((encoded, next_action_q / actor_scale))
            )
            continuation_q = min(
                int(target.forward_cache(next_state_action_q)[0][0])
                for target in targets
            )
            reward_q = int(gs[0].quantize(previous_reward))
            target_q = int(
                gs[0].saturate(
                    reward_q + gs[0].multiply(continuation_q, discount_q)
                )
            )
            if capture_this:
                captured["transition_prediction_q"] = prediction_q.copy()
                captured["target_q"] = np.asarray(target_q, dtype=np.int64)
                captured["continuation_q"] = np.asarray(continuation_q, dtype=np.int64)
            for net_index, current in enumerate(gs):
                value_q, activations, preactivations = current.forward_cache(
                    previous_state_action_q
                )
                gradients = current.local_gradients(
                    np.full_like(value_q, role_scale), activations, preactivations
                )
                td_error_q = int(current.saturate(target_q - int(value_q[0])))
                if capture_this:
                    captured[f"g{net_index}_value_q"] = value_q.copy()
                    captured[f"g{net_index}_td_error_q"] = np.asarray(td_error_q, dtype=np.int64)
                    for layer in range(len(current.weight_accumulators)):
                        captured[f"g{net_index}_gradient_W{layer}"] = gradients[0][layer].copy()
                        captured[f"g{net_index}_gradient_b{layer}"] = gradients[1][layer].copy()
                for layer in range(len(current.weight_accumulators)):
                    g_weight_traces[net_index][layer] = current.saturate_gradient(
                        fixed_round_shift(
                            g_weight_traces[net_index][layer] * decay_q,
                            actor.frac_bits,
                        )
                        + gradients[0][layer]
                    )
                    g_bias_traces[net_index][layer] = current.saturate_gradient(
                        fixed_round_shift(
                            g_bias_traces[net_index][layer] * decay_q,
                            actor.frac_bits,
                        )
                        + gradients[1][layer]
                    )
                current.apply_gradients(
                    g_weight_traces[net_index],
                    g_bias_traces[net_index],
                    args.g_local_lr * plasticity_scale,
                    modulation=-td_error_q / role_scale,
                    clip=args.eligibility_clip,
                )
                targets[net_index].polyak_from(current, args.target_local_rate)
            if capture_this:
                capture_fixed_network("transition_post", transition)
                for net_index in range(2):
                    capture_fixed_network(f"g{net_index}_post", gs[net_index])
                    capture_fixed_network(f"target_g{net_index}_post", targets[net_index])
                    for layer in range(len(gs[net_index].weight_accumulators)):
                        captured[f"g{net_index}_trace_W{layer}_post"] = g_weight_traces[net_index][layer].copy()
                        captured[f"g{net_index}_trace_b{layer}_post"] = g_bias_traces[net_index][layer].copy()

            action_q, actor_activations, actor_preactivations = actor.forward_cache(
                encoded_q, final_tanh=True
            )
            policy_input_q = gs[0].quantize(
                np.concatenate((encoded, action_q / actor_scale))
            )
            g_caches = [current.forward_cache(policy_input_q) for current in gs]
            selected = int(np.argmin([int(cache[0][0]) for cache in g_caches]))
            g_output, g_activations, g_preactivations = g_caches[selected]
            _gw, _gb, g_input_error = gs[selected].local_gradients(
                np.full_like(g_output, -role_scale), g_activations, g_preactivations
            )
            actor_gradients = actor.local_gradients(
                actor.quantize(g_input_error[-action_q.size:] / role_scale),
                actor_activations,
                actor_preactivations,
                final_tanh=True,
            )
            if capture_this:
                for layer in range(len(actor.weight_accumulators)):
                    captured[f"actor_gradient_W{layer}"] = actor_gradients[0][layer].copy()
                    captured[f"actor_gradient_b{layer}"] = actor_gradients[1][layer].copy()
            for layer in range(len(actor.weight_accumulators)):
                actor_weight_traces[layer] = actor.saturate_gradient(
                    fixed_round_shift(
                        actor_weight_traces[layer] * actor_decay_q,
                        actor.frac_bits,
                    )
                    + actor_gradients[0][layer]
                )
                actor_bias_traces[layer] = actor.saturate_gradient(
                    fixed_round_shift(
                        actor_bias_traces[layer] * actor_decay_q,
                        actor.frac_bits,
                    )
                    + actor_gradients[1][layer]
                )
            actor.apply_gradients(
                actor_weight_traces,
                actor_bias_traces,
                args.policy_local_lr,
                clip=args.eligibility_clip,
            )
            if capture_this:
                capture_fixed_network("actor_policy_post", actor)
                for layer in range(len(actor.weight_accumulators)):
                    captured[f"actor_trace_W{layer}_post"] = actor_weight_traces[layer].copy()
                    captured[f"actor_trace_b{layer}_post"] = actor_bias_traces[layer].copy()

        policy_action_q = actor.forward_cache(encoded_q, final_tanh=True)[0]
        radius = args.candidate_radius * float(
            np.clip(np.sqrt(prediction_error_ema / 0.1), 0.25, 4.0)
        )
        radius_q = int(actor.quantize(radius))
        candidates_q = [policy_action_q]
        for pattern in range(2 ** policy_action_q.size):
            signs = np.asarray(
                [1 if pattern & (1 << axis) else -1 for axis in range(policy_action_q.size)],
                dtype=np.int64,
            )
            candidates_q.append(
                np.clip(
                    policy_action_q + radius_q * signs,
                    -actor_scale,
                    actor_scale,
                )
            )
        candidates_q = candidates_q[: args.candidate_lanes]
        candidates_q_array = np.stack(candidates_q)
        candidate_inputs_q = gs[0].quantize(
            np.concatenate(
                (
                    np.repeat(encoded[None, :], len(candidates_q), axis=0),
                    candidates_q_array / actor_scale,
                ),
                axis=1,
            )
        )
        scores_q = np.minimum(
            gs[0].forward_batch(candidate_inputs_q)[:, 0],
            gs[1].forward_batch(candidate_inputs_q)[:, 0],
        )
        action_q = candidates_q_array[int(np.argmax(scores_q))]
        if capture_this:
            captured["candidate_radius_q"] = np.asarray(radius_q, dtype=np.int64)
            captured["selected_candidate"] = np.asarray(int(np.argmax(scores_q)), dtype=np.int64)
            captured["inferred_action_q"] = action_q.copy()
        if args.policy_imitation_lr > 0.0:
            actor.supervised_step(
                encoded_q,
                action_q,
                args.policy_imitation_lr * plasticity_scale,
                final_tanh=True,
            )
        if capture_this:
            capture_fixed_network("actor_final_post", actor)
        previous_state_action_q = transition.quantize(
            np.concatenate((encoded, action_q / actor_scale))
        )
        observation, reward, terminated, truncated, _ = env.step(
            action_q.astype(np.float32) / actor_scale
        )
        previous_reward = float(reward)
        success_ema = (
            args.success_decay * success_ema
            + (1.0 - args.success_decay) * previous_reward
        )
        plasticity_scale = float(
            args.minimum_plasticity
            + (1.0 - args.minimum_plasticity)
            / (
                1.0
                + np.exp(
                    np.clip(
                        args.success_plasticity_gain
                        * (success_ema - args.recovery_reward_per_step),
                        -30.0,
                        30.0,
                    )
                )
            )
        )
        rewards.append(previous_reward)
        heights.append(float(observation[0]))
        angles.append(float(observation[1]))
        if terminated or truncated:
            break
    env.close()
    if args.capture_local_update:
        if not captured:
            raise SystemExit(f"fixed capture step {args.capture_update_step} was not reached")
        capture_path = Path(args.capture_local_update)
        capture_path.parent.mkdir(parents=True, exist_ok=True)
        captured["meta_json"] = np.asarray(
            json.dumps(
                {
                    "format": "walker2d_mixed_fixed_update_v1",
                    "actor_total_bits": actor.total_bits,
                    "actor_frac_bits": actor.frac_bits,
                    "role_total_bits": gs[0].total_bits,
                    "role_frac_bits": gs[0].frac_bits,
                    "gradient_bits": gs[0].gradient_bits,
                    "transition_local_lr": args.transition_local_lr,
                    "g_local_lr": args.g_local_lr,
                    "policy_imitation_lr": args.policy_imitation_lr,
                    "target_local_rate": args.target_local_rate,
                }
            )
        )
        np.savez_compressed(capture_path, **captured)

    window = min(args.recovery_window, args.damage_step, len(rewards) - args.damage_step)
    rolling = np.convolve(
        np.asarray(rewards, dtype=np.float64),
        np.ones(window) / window,
        mode="valid",
    )
    post = rolling[max(0, args.damage_step - window + 1):]
    failures = np.flatnonzero(post < args.recovery_reward_per_step)
    failure_step = int(args.damage_step + failures[0]) if failures.size else None
    stable_recovery_step = None
    if failures.size:
        for index in range(int(failures[0]) + 1, len(post)):
            if np.all(post[index:] >= args.recovery_reward_per_step):
                stable_recovery_step = int(args.damage_step + index)
                break
    result = {
        "engine": "five_role_neuron_local_bittrue_mixed_fixed",
        "numeric": (
            f"actor_q{args.fixed_actor_total_bits - args.fixed_actor_frac_bits - 1}."
            f"{args.fixed_actor_frac_bits}_roles_q"
            f"{args.fixed_total_bits - args.fixed_frac_bits - 1}."
            f"{args.fixed_frac_bits}_weight_activation_"
            f"{args.fixed_gradient_bits - args.fixed_frac_bits - 1}."
            f"{args.fixed_frac_bits}_trace_q{args.fixed_total_bits + 16}_accumulator_q30_rates"
        ),
        "steps_completed": len(rewards),
        "clean_reward_per_step": float(np.mean(rewards[args.damage_step-window:args.damage_step])),
        "immediate_damaged_reward_per_step": float(np.mean(rewards[args.damage_step:args.damage_step+window])),
        "tail_reward_per_step": float(np.mean(rewards[-window:])),
        "minimum_post_damage_rolling_reward": float(np.min(post)),
        "failure_step": failure_step,
        "stable_recovery_step": stable_recovery_step,
        "strict_recovery_passed": failure_step is not None and stable_recovery_step is not None,
        "minimum_height": float(np.min(heights)),
        "maximum_absolute_torso_angle": float(np.max(np.abs(angles))),
        "continuous_single_reset": True,
        "post_damage_reset": False,
        "deployment_replay": False,
        "deployment_autograd": False,
    }
    output = Path(args.output).with_suffix(".json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if result["strict_recovery_passed"] else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--tolerance", type=float, default=1e-5)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--train-walker", action="store_true")
    parser.add_argument("--render-walker", action="store_true")
    parser.add_argument("--audit-pc-transition", action="store_true")
    parser.add_argument("--audit-pc-policy", action="store_true")
    parser.add_argument("--audit-local-deployment", action="store_true")
    parser.add_argument("--run-local-walker", action="store_true")
    parser.add_argument("--export-hardware-artifact", action="store_true")
    parser.add_argument("--qat-policy", action="store_true")
    parser.add_argument("--audit-q4-mac-policy", action="store_true")
    parser.add_argument("--qat-policy-state")
    parser.add_argument("--run-local-damage", action="store_true")
    parser.add_argument("--run-fixed-local-damage", action="store_true")
    parser.add_argument("--audit-local-update-vector")
    parser.add_argument("--audit-fixed-local-update-vector")
    parser.add_argument("--fixed-update-tolerance-lsb", type=int, default=8)
    parser.add_argument("--fixed-total-bits", type=int, default=32)
    parser.add_argument("--fixed-frac-bits", type=int, default=20)
    parser.add_argument("--fixed-gradient-bits", type=int, default=40)
    parser.add_argument("--fixed-actor-total-bits", type=int, default=24)
    parser.add_argument("--fixed-actor-frac-bits", type=int, default=16)
    parser.add_argument("--fixed-actor-gradient-bits", type=int, default=32)
    parser.add_argument("--timesteps", type=int, default=500_000)
    parser.add_argument("--learning-starts", type=int, default=5_000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--buffer-size", type=int, default=1_000_000)
    parser.add_argument("--discount", type=float, default=0.99)
    parser.add_argument("--load-checkpoint")
    parser.add_argument("--pc-transition", action="store_true")
    parser.add_argument("--pc-g", action="store_true")
    parser.add_argument("--pc-policy", action="store_true")
    parser.add_argument("--eval-episodes", type=int, default=5)
    parser.add_argument("--acceptance-threshold", type=float, default=1_500.0)
    parser.add_argument(
        "--output",
        default="runs/rl_aif_equivalence/walker2d_augmented_aif",
    )
    parser.add_argument(
        "--checkpoint",
        default="runs/rl_aif_equivalence/walker2d_augmented_aif_seed7_500k.zip",
    )
    parser.add_argument(
        "--render-output",
        default="runs/demo_videos/walker2d_rl_equivalent_aif_gait.mp4",
    )
    parser.add_argument("--render-seed", type=int, default=100_007)
    parser.add_argument("--fps", type=int, default=50)
    parser.add_argument("--continuous-steps", type=int, default=1_500)
    parser.add_argument("--damage-step", type=int, default=500)
    parser.add_argument("--damage-scale", type=float, default=0.5)
    parser.add_argument("--damage-actuators", default="0,1,2")
    parser.add_argument("--push-step", type=int, default=-1)
    parser.add_argument("--push-duration", type=int, default=0)
    parser.add_argument("--push-force", type=float, default=0.0)
    parser.add_argument("--damage-render-output")
    parser.add_argument("--render-stride", type=int, default=5)
    parser.add_argument("--recovery-window", type=int, default=100)
    parser.add_argument("--recovery-reward-per-step", type=float, default=1.5)
    parser.add_argument("--recovery-sustain-windows", type=int, default=100)
    parser.add_argument("--online-local-adaptation", action="store_true")
    parser.add_argument("--transition-local-lr", type=float, default=1e-5)
    parser.add_argument("--g-local-lr", type=float, default=1e-5)
    parser.add_argument("--policy-local-lr", type=float, default=1e-7)
    parser.add_argument("--target-local-rate", type=float, default=0.005)
    parser.add_argument("--eligibility-decay", type=float, default=0.95)
    parser.add_argument("--eligibility-clip", type=float, default=10.0)
    parser.add_argument("--qat-collection-episodes", type=int, default=50)
    parser.add_argument("--qat-epochs", type=int, default=20)
    parser.add_argument("--qat-learning-rate", type=float, default=1e-4)
    parser.add_argument("--q-total-bits", type=int, default=14)
    parser.add_argument("--q-frac-bits", type=int, default=10)
    parser.add_argument("--qat-extra-observations")
    parser.add_argument("--qat-initial-state")
    parser.add_argument("--save-observations")
    parser.add_argument("--capture-local-update")
    parser.add_argument("--capture-update-step", type=int, default=2600)
    parser.add_argument("--action-inference-steps", type=int, default=0)
    parser.add_argument("--action-inference-lr", type=float, default=1e-3)
    parser.add_argument("--policy-imitation-lr", type=float, default=0.0)
    parser.add_argument("--candidate-lanes", type=int, default=1)
    parser.add_argument("--candidate-radius", type=float, default=0.02)
    parser.add_argument("--g-eligibility", action="store_true")
    parser.add_argument("--g-eligibility-decay", type=float, default=0.95)
    parser.add_argument("--success-decay", type=float, default=0.99)
    parser.add_argument("--success-plasticity-gain", type=float, default=1.0)
    parser.add_argument("--minimum-plasticity", type=float, default=0.01)
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")
    if args.train_walker:
        return train_walker(args)
    if args.render_walker:
        return render_walker(args)
    if args.audit_pc_transition:
        result = run_transition_pc_audit(
            args.seed, args.tolerance, torch.device(args.device)
        )
        print(json.dumps(asdict(result), indent=2, sort_keys=True))
        return 0 if result.passed else 1
    if args.audit_pc_policy:
        result = run_policy_pc_audit(
            args.checkpoint,
            args.seed,
            args.tolerance,
            torch.device(args.device),
        )
        print(json.dumps(asdict(result), indent=2, sort_keys=True))
        return 0 if result.passed else 1
    if args.audit_local_deployment:
        return audit_local_deployment(args)
    if args.run_local_walker:
        return run_local_walker(args)
    if args.export_hardware_artifact:
        return export_hardware_artifact(args)
    if args.qat_policy:
        return train_qat_policy(args)
    if args.audit_q4_mac_policy:
        return audit_q4_mac_policy(args)
    if args.run_local_damage:
        return run_local_damage(args)
    if args.run_fixed_local_damage:
        return run_fixed_local_damage(args)
    if args.audit_local_update_vector:
        return audit_local_update_vector(args)
    if args.audit_fixed_local_update_vector:
        return audit_fixed_local_update_vector(args)
    result = run_audit(args.seed, args.tolerance, torch.device(args.device))
    print(json.dumps(asdict(result), indent=2, sort_keys=True))
    return 0 if result.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
