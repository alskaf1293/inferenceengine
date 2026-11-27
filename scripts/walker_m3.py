"""Historical Walker2d M0-to-M3 transition and adaptation experiment."""

from __future__ import annotations

import argparse

import copy

import json

import math

import time

from pathlib import Path

import gymnasium as gym

import numpy as np

import torch

import torch.nn as nn

import torch.nn.functional as F

class ResidualGaussianObservation(nn.Module):
    """Identity at initialization, with trainable encoder/decoder residuals."""

    def __init__(self, dimension: int, hidden: int) -> None:
        super().__init__()
        self.encoder_residual = nn.Sequential(
            nn.Linear(dimension, hidden), nn.Tanh(), nn.Linear(hidden, dimension)
        )
        self.decoder_residual = nn.Sequential(
            nn.Linear(dimension, hidden), nn.Tanh(), nn.Linear(hidden, dimension)
        )
        self.log_variance = nn.Parameter(torch.full((dimension,), -6.0))
        nn.init.zeros_(self.encoder_residual[-1].weight)
        nn.init.zeros_(self.encoder_residual[-1].bias)
        nn.init.zeros_(self.decoder_residual[-1].weight)
        nn.init.zeros_(self.decoder_residual[-1].bias)

    def encode(self, observation: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean = observation + self.encoder_residual(observation)
        return mean, self.log_variance.expand_as(mean).clamp(-10.0, 2.0)

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        return latent + self.decoder_residual(latent)

class GaussianTransition(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 2 * state_dim),
        )

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean, log_variance = self.net(torch.cat((state, action), dim=1)).chunk(2, dim=1)
        return mean, log_variance.clamp(-10.0, 4.0)

def gaussian_kl(
    posterior_mean: torch.Tensor,
    posterior_log_variance: torch.Tensor,
    prior_mean: torch.Tensor,
    prior_log_variance: torch.Tensor,
) -> torch.Tensor:
    return 0.5 * (
        prior_log_variance
        - posterior_log_variance
        + (
            posterior_log_variance.exp()
            + (posterior_mean - prior_mean).square()
        ) / prior_log_variance.exp()
        - 1.0
    ).sum(dim=1, keepdim=True)

def conversion_mix(step: int, start: int, end: int) -> float:
    if step < start:
        return 0.0
    if end <= start:
        return 1.0
    return float(np.clip((step - start) / (end - start), 0.0, 1.0))

def actor_statistics(actor: nn.Module, state: torch.Tensor) -> tuple[torch.Tensor, ...]:
    latent = actor.latent_pi(state)
    mean = actor.mu(latent)
    log_std = actor.log_std(latent).clamp(-20.0, 2.0)
    return mean, log_std, log_std.exp()

def log_probability(
    raw_action: torch.Tensor,
    action: torch.Tensor,
    mean: torch.Tensor,
    log_std: torch.Tensor,
    std: torch.Tensor,
) -> torch.Tensor:
    normalized = (raw_action - mean) / std
    gaussian = -0.5 * (
        normalized.square() + 2.0 * log_std + math.log(2.0 * math.pi)
    )
    squash = torch.log((1.0 - action.square()).clamp_min(1e-6))
    return (gaussian - squash).sum(dim=1, keepdim=True)

def variational_policy_loss(
    actor: nn.Module,
    critic: nn.Module,
    state: torch.Tensor,
    temperature: float,
    samples: int,
) -> torch.Tensor:
    repeated = state.repeat_interleave(samples, dim=0)
    mean, log_std, std = actor_statistics(actor, repeated)
    with torch.no_grad():
        raw_action = mean + std * torch.randn_like(mean)
        action = torch.tanh(raw_action)
    log_prob = log_probability(raw_action, action, mean, log_std, std)
    with torch.no_grad():
        minimum_q = torch.cat(critic(repeated, action), dim=1).min(
            dim=1, keepdim=True
        ).values
        energy = log_prob.detach() - minimum_q / temperature
        energy = energy.reshape(-1, samples)
        energy -= energy.mean(dim=1, keepdim=True)
    return (energy.reshape(-1, 1) * log_prob).mean() * temperature

def evaluate_m0_to_m3(
    env: gym.Env,
    actor: nn.Module,
    observation_model: ResidualGaussianObservation,
    device: torch.device,
    seed: int,
    episodes: int,
) -> tuple[list[float], list[int]]:
    returns: list[float] = []
    lengths: list[int] = []
    for episode in range(episodes):
        observation, _ = env.reset(seed=seed + 100_000 + episode)
        total = 0.0
        for step in range(1000):
            with torch.no_grad():
                obs = torch.as_tensor(observation, dtype=torch.float32, device=device).reshape(1, -1)
                state, _ = observation_model.encode(obs)
                action = actor(state, deterministic=True)[0].cpu().numpy()
            observation, reward, terminated, truncated, _ = env.step(action)
            total += float(reward)
            if terminated or truncated:
                break
        returns.append(total)
        lengths.append(step + 1)
    return returns, lengths

def run_m0_to_m3_cli(argv: list[str] | None = None) -> int:
    from stable_baselines3 import SAC
    from stable_baselines3.common.utils import polyak_update
    parser = argparse.ArgumentParser()
    parser.add_argument("--m0-checkpoint", required=True)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--timesteps", type=int, default=100_000)
    parser.add_argument("--learning-starts", type=int, default=1_000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--buffer-size", type=int, default=100_000)
    parser.add_argument(
        "--live-transition-only",
        action="store_true",
        help=(
            "Consume the just-observed transition exactly once with batch size 1; "
            "do not allocate, address, or sample replay memory."
        ),
    )
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--observation-lr", type=float, default=1e-9)
    parser.add_argument("--transition-lr", type=float, default=1e-5)
    parser.add_argument("--g-lr", type=float, default=1e-7)
    parser.add_argument("--policy-lr", type=float, default=1e-9)
    parser.add_argument("--discount", type=float, default=0.99)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--target-rate", type=float, default=0.005)
    parser.add_argument("--conversion-start", type=int, default=20_000)
    parser.add_argument("--conversion-end", type=int, default=70_000)
    parser.add_argument("--policy-samples", type=int, default=64)
    parser.add_argument("--epistemic-weight", type=float, default=0.01)
    parser.add_argument("--epistemic-clip", type=float, default=10.0)
    parser.add_argument("--freeze-identity-encoder", action="store_true")
    parser.add_argument("--gradient-clip", type=float, default=10.0)
    parser.add_argument("--eval-episodes", type=int, default=5)
    parser.add_argument("--acceptance-threshold", type=float, default=1_500.0)
    parser.add_argument("--log-every", type=int, default=10_000)
    parser.add_argument(
        "--output", default="runs/millidge_m3/m0_to_m3_walker_seed7_100k"
    )
    args = parser.parse_args(argv)

    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")
    if args.learning_starts < args.batch_size:
        raise SystemExit("--learning-starts must be at least --batch-size")
    if args.live_transition_only and args.batch_size != 1:
        raise SystemExit("--live-transition-only requires --batch-size 1")
    if args.policy_samples < 2:
        raise SystemExit("--policy-samples must be at least 2")

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed + 811_337)
    device = torch.device(args.device)
    env = gym.make("Walker2d-v5")
    observation_dim = int(np.prod(env.observation_space.shape))
    action_dim = int(np.prod(env.action_space.shape))
    source = SAC.load(args.m0_checkpoint, env=env, device=device)
    actor = source.actor
    reference_actor = copy.deepcopy(actor).requires_grad_(False)
    critic = source.critic
    critic_target = copy.deepcopy(source.critic_target)
    observation_model = ResidualGaussianObservation(observation_dim, args.hidden).to(device)
    transition = GaussianTransition(observation_dim, action_dim, args.hidden).to(device)

    for group in actor.optimizer.param_groups:
        group["lr"] = args.policy_lr
    for group in critic.optimizer.param_groups:
        group["lr"] = args.g_lr
    if args.freeze_identity_encoder:
        observation_model.encoder_residual.requires_grad_(False)
        observation_model.log_variance.requires_grad_(False)
    observation_parameters = list(
        observation_model.decoder_residual.parameters()
    )
    if not args.freeze_identity_encoder:
        observation_parameters += list(
            observation_model.encoder_residual.parameters()
        )
        observation_parameters += [observation_model.log_variance]
    transition_parameters = list(transition.parameters())
    observation_optimizer = torch.optim.Adam(
        observation_parameters, lr=args.observation_lr
    )
    transition_optimizer = torch.optim.Adam(
        transition_parameters, lr=args.transition_lr
    )

    with torch.no_grad():
        audit_obs = torch.randn(1024, observation_dim, device=device)
        audit_state, _ = observation_model.encode(audit_obs)
        identity_error = float((audit_state - audit_obs).abs().max().cpu())
        source_action = actor(audit_obs, deterministic=True)
        wrapped_action = actor(audit_state, deterministic=True)
        action_parity_error = float((wrapped_action - source_action).abs().max().cpu())
    if identity_error != 0.0 or action_parity_error != 0.0:
        raise RuntimeError("M1 identity wrapper failed exact action parity")

    initial_returns, initial_lengths = evaluate_m0_to_m3(
        env, actor, observation_model, device, args.seed, args.eval_episodes
    )

    observations = actions = rewards = next_observations = dones = None
    if not args.live_transition_only:
        observations = np.zeros((args.buffer_size, observation_dim), dtype=np.float32)
        actions = np.zeros((args.buffer_size, action_dim), dtype=np.float32)
        rewards = np.zeros((args.buffer_size, 1), dtype=np.float32)
        next_observations = np.zeros((args.buffer_size, observation_dim), dtype=np.float32)
        dones = np.zeros((args.buffer_size, 1), dtype=np.float32)
    replay_size = 0
    replay_write = 0
    observation, _ = env.reset(seed=args.seed)
    losses: dict[str, list[float]] = {
        "reconstruction": [], "transition_kl": [], "critic": [],
        "sac_policy": [], "variational_policy": [], "epistemic": [],
    }
    updates = 0
    fully_converted_updates = 0
    started = time.perf_counter()

    for step in range(args.timesteps):
        with torch.no_grad():
            obs_tensor = torch.as_tensor(observation, dtype=torch.float32, device=device).reshape(1, -1)
            state, _ = observation_model.encode(obs_tensor)
            action, _ = actor.action_log_prob(state)
            action = action[0].cpu().numpy().astype(np.float32)

        next_observation, reward, terminated, truncated, _ = env.step(action)
        done = bool(terminated or truncated)
        if not args.live_transition_only:
            assert observations is not None and actions is not None
            assert rewards is not None and next_observations is not None
            assert dones is not None
            observations[replay_write] = observation
            actions[replay_write] = action
            rewards[replay_write, 0] = float(reward)
            next_observations[replay_write] = next_observation
            dones[replay_write, 0] = float(done)
            replay_write = (replay_write + 1) % args.buffer_size
            replay_size = min(replay_size + 1, args.buffer_size)

        if step + 1 >= args.learning_starts:
            if args.live_transition_only:
                obs = torch.as_tensor(
                    np.asarray(observation, dtype=np.float32).reshape(1, -1),
                    device=device,
                )
                act = torch.as_tensor(action.reshape(1, -1), device=device)
                rew = torch.as_tensor([[float(reward)]], dtype=torch.float32, device=device)
                next_obs = torch.as_tensor(
                    np.asarray(next_observation, dtype=np.float32).reshape(1, -1),
                    device=device,
                )
                terminal = torch.as_tensor(
                    [[float(done)]], dtype=torch.float32, device=device
                )
            else:
                assert observations is not None and actions is not None
                assert rewards is not None and next_observations is not None
                assert dones is not None
                indices = rng.integers(0, replay_size, size=args.batch_size)
                obs = torch.as_tensor(observations[indices], device=device)
                act = torch.as_tensor(actions[indices], device=device)
                rew = torch.as_tensor(rewards[indices], device=device)
                next_obs = torch.as_tensor(next_observations[indices], device=device)
                terminal = torch.as_tensor(dones[indices], device=device)
            mix = conversion_mix(step + 1, args.conversion_start, args.conversion_end)

            state_mean, state_log_variance = observation_model.encode(obs)
            next_mean, next_log_variance = observation_model.encode(next_obs)
            prior_mean, prior_log_variance = transition(state_mean, act)
            reconstruction_loss = 0.5 * (
                F.mse_loss(observation_model.decode(state_mean), obs)
                + F.mse_loss(observation_model.decode(next_mean), next_obs)
            )
            transition_kl = gaussian_kl(
                next_mean, next_log_variance, prior_mean, prior_log_variance
            ).mean()
            model_loss = reconstruction_loss + 0.01 * transition_kl
            observation_optimizer.zero_grad(set_to_none=True)
            transition_optimizer.zero_grad(set_to_none=True)
            model_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                observation_parameters, args.gradient_clip
            )
            torch.nn.utils.clip_grad_norm_(
                transition_parameters, args.gradient_clip
            )
            observation_optimizer.step()
            transition_optimizer.step()

            state = state_mean.detach()
            next_state = next_mean.detach()
            with torch.no_grad():
                next_action, next_log_prob = actor.action_log_prob(next_state)
                next_q = torch.cat(critic_target(next_state, next_action), dim=1).min(
                    dim=1, keepdim=True
                ).values
                epistemic = gaussian_kl(
                    next_mean.detach(), next_log_variance.detach(),
                    prior_mean.detach(), prior_log_variance.detach(),
                ).clamp_max(args.epistemic_clip)
                q_target = rew + args.temperature * mix * args.epistemic_weight * epistemic
                q_target += (1.0 - terminal) * args.discount * (
                    next_q - args.temperature * next_log_prob.reshape(-1, 1)
                )

            q_values = critic(state, act)
            critic_loss = 0.5 * sum(F.mse_loss(q, q_target) for q in q_values)
            critic.optimizer.zero_grad(set_to_none=True)
            critic_loss.backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), args.gradient_clip)
            critic.optimizer.step()

            sampled_action, sampled_log_prob = actor.action_log_prob(state)
            minimum_q = torch.cat(critic(state, sampled_action), dim=1).min(
                dim=1, keepdim=True
            ).values
            sac_policy_loss = (
                args.temperature * sampled_log_prob.reshape(-1, 1) - minimum_q
            ).mean()
            variational_loss = variational_policy_loss(
                actor, critic, state, args.temperature, args.policy_samples
            )
            policy_loss = (1.0 - mix) * sac_policy_loss + mix * variational_loss
            actor.optimizer.zero_grad(set_to_none=True)
            policy_loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), args.gradient_clip)
            actor.optimizer.step()
            polyak_update(critic.parameters(), critic_target.parameters(), args.target_rate)
            updates += 1
            if mix == 1.0:
                fully_converted_updates += 1
            losses["reconstruction"].append(float(reconstruction_loss.detach()))
            losses["transition_kl"].append(float(transition_kl.detach()))
            losses["critic"].append(float(critic_loss.detach()))
            losses["sac_policy"].append(float(sac_policy_loss.detach()))
            losses["variational_policy"].append(float(variational_loss.detach()))
            losses["epistemic"].append(float(epistemic.mean()))

        observation = np.asarray(next_observation, dtype=np.float32)
        if done:
            observation, _ = env.reset()
        if args.log_every and (step + 1) % args.log_every == 0:
            tail_transition = losses["transition_kl"][-1000:]
            print(json.dumps({
                "step": step + 1,
                "updates": updates,
                "conversion_mix": conversion_mix(step + 1, args.conversion_start, args.conversion_end),
                "transition_kl": (
                    float(np.mean(tail_transition)) if tail_transition else None
                ),
            }), flush=True)

    elapsed = time.perf_counter() - started
    final_returns, final_lengths = evaluate_m0_to_m3(
        env, actor, observation_model, device, args.seed, args.eval_episodes
    )
    with torch.no_grad():
        final_state, _ = observation_model.encode(audit_obs)
        final_action = actor(final_state, deterministic=True)
        source_action = reference_actor(audit_obs, deterministic=True)
        final_action_drift = float((final_action - source_action).abs().max().cpu())
    env.close()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "format": "m0_to_m3_walker_reference_v1",
        "actor": actor.state_dict(),
        "critic": critic.state_dict(),
        "critic_target": critic_target.state_dict(),
        "observation_model": observation_model.state_dict(),
        "transition": transition.state_dict(),
        "updates": updates,
    }, output.with_suffix(".pt"))
    final_mix = conversion_mix(args.timesteps, args.conversion_start, args.conversion_end)
    mean_return = float(np.mean(final_returns))
    result = {
        "method": (
            "m3_from_first_update_live_transition_reference"
            if args.live_transition_only
            and args.conversion_start == 0
            and args.conversion_end == 0
            else (
                "m0_to_m3_live_transition_reference"
                if args.live_transition_only
                else "m0_to_m3_gradual_batch_reference"
            )
        ),
        "algorithm_scope": (
            "continuous_action_m3_from_first_update"
            if args.live_transition_only
            and args.conversion_start == 0
            and args.conversion_end == 0
            else (
                "continuous_action_live_transition_conversion"
                if args.live_transition_only
                else "continuous_action_batch_reference_conversion"
            )
        ),
        "neutral_initialization": False,
        "checkpoint_loaded": True,
        "source_m0_neutral_initialization": True,
        "strict_algorithm1_claim": False,
        "roles": ["encoder", "decoder", "transition", "policy", "g"],
        "hardware_claim": False,
        "strict_online_claim": False,
        "online_transition_consumption": args.live_transition_only,
        "source_checkpoint": args.m0_checkpoint,
        "source_identity_max_abs_error": identity_error,
        "source_action_max_abs_error": action_parity_error,
        "final_action_max_abs_drift_on_audit": final_action_drift,
        "initial_eval_returns": initial_returns,
        "initial_eval_lengths": initial_lengths,
        "initial_mean_eval_return": float(np.mean(initial_returns)),
        "timesteps": args.timesteps,
        "updates": updates,
        "batch_size": args.batch_size,
        "replay": not args.live_transition_only,
        "addressable_replay": not args.live_transition_only,
        "centralized_replay": not args.live_transition_only,
        "replay_sampler": not args.live_transition_only,
        "minibatch_reconstruction": not args.live_transition_only,
        "autograd_backward": True,
        "external_optimizer": "adam",
        "target_g_network": True,
        "observation_model": (
            "fixed_identity_encoder_trainable_decoder"
            if args.freeze_identity_encoder
            else "trainable_identity_initialized_gaussian_residual"
        ),
        "transition_model": "learned_diagonal_gaussian",
        "g_mapping": "G=-min(Q1,Q2)/temperature",
        "g_target": "reward_preference_plus_epistemic_value_plus_soft_bootstrap",
        "action_selection": "sample_from_learned_policy",
        "policy_objective": "continuous_variational_free_energy_score_estimator",
        "conversion_start": args.conversion_start,
        "conversion_end": args.conversion_end,
        "final_conversion_mix": final_mix,
        "fully_converted_updates": fully_converted_updates,
        "elapsed_seconds": elapsed,
        "eval_returns": final_returns,
        "eval_lengths": final_lengths,
        "mean_eval_return": mean_return,
        "acceptance_threshold": args.acceptance_threshold,
        "passed": bool(final_mix == 1.0 and mean_return >= args.acceptance_threshold and min(final_lengths) == 1000),
        "tail_losses": {
            key: float(np.mean(value[-1000:])) if value else None
            for key, value in losses.items()
        },
    }
    output.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n", encoding="ascii")
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(run_m0_to_m3_cli())
