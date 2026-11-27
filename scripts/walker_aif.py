"""Walker2d SAC-derived AIF acquisition and fall-pose evaluation."""

from __future__ import annotations

import argparse

import json

import time

from pathlib import Path

import numpy as np

import torch

import torch.nn as nn

import torch.nn.functional as F

import gymnasium as gym

class WalkerFallResetWrapper(gym.Wrapper):
    """Expose physically forwarded fallen states during acquisition only."""

    def __init__(
        self,
        env: gym.Env,
        *,
        probability: float,
        seed: int,
        minimum_angle: float,
        maximum_angle: float,
        minimum_height: float,
        maximum_height: float,
    ) -> None:
        super().__init__(env)
        self.probability = probability
        self.rng = np.random.default_rng(seed)
        self.minimum_angle = minimum_angle
        self.maximum_angle = maximum_angle
        self.minimum_height = minimum_height
        self.maximum_height = maximum_height
        self.last_reset_was_fallen = False

    def reset(self, **kwargs: object) -> tuple[np.ndarray, dict[str, object]]:
        observation, info = self.env.reset(**kwargs)
        self.last_reset_was_fallen = bool(self.rng.random() < self.probability)
        if not self.last_reset_was_fallen:
            return observation, info

        base = self.env.unwrapped
        qpos = np.asarray(base.data.qpos, dtype=np.float64).copy()
        qvel = np.asarray(base.data.qvel, dtype=np.float64).copy()
        direction = -1.0 if self.rng.random() < 0.5 else 1.0
        qpos[1] = self.rng.uniform(self.minimum_height, self.maximum_height)
        qpos[2] = direction * self.rng.uniform(
            self.minimum_angle, self.maximum_angle
        )
        qpos[3:] = self.rng.uniform(-0.65, 0.65, size=qpos.shape[0] - 3)
        qvel[:] = self.rng.normal(0.0, 0.08, size=qvel.shape)
        base.set_state(qpos, qvel)
        observation = np.asarray(base._get_obs(), dtype=np.float32)
        info = dict(info)
        info["fallen_reset"] = True
        return observation, info

def make_walker_training_env(args: argparse.Namespace) -> gym.Env:
    env = gym.make(
        "Walker2d-v5",
        terminate_when_unhealthy=not args.fall_recovery_training,
    )
    if not args.fall_recovery_training:
        return env
    return WalkerFallResetWrapper(
        env,
        probability=args.fall_reset_probability,
        seed=args.seed + 73_001,
        minimum_angle=args.fall_angle_min,
        maximum_angle=args.fall_angle_max,
        minimum_height=args.fall_height_min,
        maximum_height=args.fall_height_max,
    )

def evaluate_walker_fall_recovery(args: argparse.Namespace) -> int:
    """Evaluate deterministic get-up-to-gait recovery without resetting a trial."""
    from stable_baselines3 import SAC
    from stable_baselines3.common.save_util import load_from_zip_file

    if not args.load_checkpoint:
        raise SystemExit("--evaluate-fall-recovery requires --load-checkpoint")
    env = gym.make("Walker2d-v5", terminate_when_unhealthy=False)
    _data, parameters, _variables = load_from_zip_file(
        args.load_checkpoint, device=args.device
    )
    if "policy" not in parameters:
        raise SystemExit(f"checkpoint has no policy state: {args.load_checkpoint}")
    model = SAC("MlpPolicy", env, device=args.device, verbose=0)
    model.policy.load_state_dict(parameters["policy"])
    poses = (
        (0.52, -1.20),
        (0.52, 1.20),
        (0.60, -1.00),
        (0.60, 1.00),
        (0.70, -0.85),
        (0.70, 0.85),
    )
    trials: list[dict[str, object]] = []
    for trial, (height, angle) in enumerate(poses):
        observation, _ = env.reset(seed=args.seed + 410_000 + trial)
        base = env.unwrapped
        qpos = np.asarray(base.data.qpos, dtype=np.float64).copy()
        qvel = np.zeros_like(np.asarray(base.data.qvel, dtype=np.float64))
        qpos[1] = height
        qpos[2] = angle
        pose_rng = np.random.default_rng(args.seed + 510_000 + trial)
        qpos[3:] = pose_rng.uniform(-0.55, 0.55, size=qpos.shape[0] - 3)
        base.set_state(qpos, qvel)
        observation = np.asarray(base._get_obs(), dtype=np.float32)
        heights: list[float] = []
        angles: list[float] = []
        velocities: list[float] = []
        recovered_step: int | None = None
        previous_x = float(base.data.qpos[0])
        for step in range(args.fall_eval_steps):
            action, _ = model.predict(observation, deterministic=True)
            observation, _reward, _terminated, truncated, _ = env.step(action)
            current_x = float(base.data.qpos[0])
            heights.append(float(base.data.qpos[1]))
            angles.append(float(base.data.qpos[2]))
            velocities.append((current_x - previous_x) / float(base.dt))
            previous_x = current_x
            window = args.fall_recovery_window
            if step + 1 >= window:
                height_window = np.asarray(heights[-window:])
                angle_window = np.abs(np.asarray(angles[-window:]))
                velocity_window = np.asarray(velocities[-window:])
                if (
                    float(np.mean(height_window)) >= args.fall_recovery_height
                    and float(np.min(height_window)) >= args.fall_recovery_min_height
                    and float(np.mean(angle_window)) <= args.fall_recovery_angle
                    and float(np.mean(velocity_window)) >= args.fall_recovery_velocity
                ):
                    recovered_step = step + 1 - window
                    break
            if truncated:
                break
        initial_window = min(args.fall_recovery_window, len(heights))
        initially_failed = bool(
            height < args.fall_recovery_min_height
            or abs(angle) > args.fall_recovery_angle
        )
        trials.append(
            {
                "trial": trial,
                "initial_height": height,
                "initial_angle": angle,
                "initially_failed": initially_failed,
                "recovered_step": recovered_step,
                "recovered": recovered_step is not None,
                "minimum_height": float(np.min(heights[:initial_window])),
                "maximum_absolute_angle": float(np.max(np.abs(angles))),
                "tail_velocity": float(np.mean(velocities[-initial_window:])),
            }
        )
    env.close()
    passed = all(bool(trial["initially_failed"] and trial["recovered"]) for trial in trials)
    result = {
        "mode": "walker_fall_to_gait_evaluation",
        "checkpoint": args.load_checkpoint,
        "single_uninterrupted_trajectory_per_trial": True,
        "post_fall_reset": False,
        "external_recovery_controller": False,
        "replay_during_evaluation": False,
        "recovery_window": args.fall_recovery_window,
        "thresholds": {
            "mean_height": args.fall_recovery_height,
            "minimum_height": args.fall_recovery_min_height,
            "mean_absolute_angle": args.fall_recovery_angle,
            "mean_forward_velocity": args.fall_recovery_velocity,
        },
        "trials": trials,
        "passed": passed,
    }
    output = Path(args.output).with_suffix(".fall_recovery.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if passed else 1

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

def augmented_aif_actor_loss(
    corresponding_g: torch.Tensor,
    log_probability: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    # G = -Q/temperature, so temperature * (log pi + G) is the SAC loss.
    return temperature * (log_probability + corresponding_g).mean()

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

    env = make_walker_training_env(args)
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
        from stable_baselines3.common.save_util import load_from_zip_file

        _data, source_parameters, source_variables = load_from_zip_file(
            args.load_checkpoint, device=args.device
        )
        model.policy.load_state_dict(source_parameters["policy"])
        model.actor.optimizer.load_state_dict(source_parameters["actor.optimizer"])
        model.critic.optimizer.load_state_dict(source_parameters["critic.optimizer"])
        if "transition_role" in source_parameters:
            model.transition_role.load_state_dict(source_parameters["transition_role"])
        if "transition_optimizer" in source_parameters:
            model.transition_optimizer.load_state_dict(
                source_parameters["transition_optimizer"]
            )
        if (
            model.ent_coef_optimizer is not None
            and "ent_coef_optimizer" in source_parameters
            and model.log_ent_coef is not None
            and "log_ent_coef" in source_variables
        ):
            model.ent_coef_optimizer.load_state_dict(
                source_parameters["ent_coef_optimizer"]
            )
            model.log_ent_coef.data.copy_(source_variables["log_ent_coef"].data)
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
        "fall_recovery_training": args.fall_recovery_training,
        "fall_reset_probability": args.fall_reset_probability,
        "fall_angle_range": [args.fall_angle_min, args.fall_angle_max],
        "fall_height_range": [args.fall_height_min, args.fall_height_max],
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--train-walker", action="store_true")
    mode.add_argument("--evaluate-fall-recovery", action="store_true")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--fall-recovery-training", action="store_true", help="Acquire Walker gait and get-up behavior from a mixture of ordinary and physically forwarded fallen reset states.")
    parser.add_argument("--fall-reset-probability", type=float, default=0.5)
    parser.add_argument("--fall-angle-min", type=float, default=0.8)
    parser.add_argument("--fall-angle-max", type=float, default=1.35)
    parser.add_argument("--fall-height-min", type=float, default=0.45)
    parser.add_argument("--fall-height-max", type=float, default=0.75)
    parser.add_argument("--fall-eval-steps", type=int, default=2000)
    parser.add_argument("--fall-recovery-window", type=int, default=200)
    parser.add_argument("--fall-recovery-height", type=float, default=1.0)
    parser.add_argument("--fall-recovery-min-height", type=float, default=0.8)
    parser.add_argument("--fall-recovery-angle", type=float, default=0.7, help="Maximum mean absolute torso angle; 0.7 includes the measured 0.583-rad clean-gait tail while remaining below Walker2d's 1.0-rad healthy bound.")
    parser.add_argument("--fall-recovery-velocity", type=float, default=0.3)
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
    args = parser.parse_args()
    if args.evaluate_fall_recovery:
        return evaluate_walker_fall_recovery(args)
    return train_walker(args)


if __name__ == "__main__":
    raise SystemExit(main())
