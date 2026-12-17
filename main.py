"""Discrete SAC on CartPole with an optional observation autoencoder."""

import argparse
import csv
import os
from copy import deepcopy

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

STATE_SIZE = 4
ACTION_SIZE = 2


class MLP(nn.Module):
    def __init__(self, in_dim, hidden, out_dim):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, out_dim)
        self.reset_parameters()

    def reset_parameters(self):
        for layer in (self.fc1, self.fc2):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        return self.fc2(F.relu(self.fc1(x)))

class GaussianLatent(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.mean = MLP(input_size, 128, STATE_SIZE)
        self.log_var = MLP(input_size, 128, STATE_SIZE)
        nn.init.zeros_(self.log_var.fc2.weight)
        nn.init.constant_(self.log_var.fc2.bias, -4.0)

    def forward(self, x):
        return self.mean(x)

    def distribution(self, x):
        mean = self(x)
        log_var = self.log_var(x).clamp(-8.0, 2.0)
        return torch.distributions.Normal(mean, (0.5 * log_var).exp())

def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


class ObservationAutoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = GaussianLatent(STATE_SIZE)
        self.decoder = MLP(STATE_SIZE, 128, STATE_SIZE)


def train_sac(steps, seed, autoencoder, encoder_checkpoint, out_csv,
              transition_weight=0.0, epistemic_weight=0.0):
    torch.set_num_threads(1)
    set_seed(seed)
    rng = np.random.default_rng(seed)

    actor = MLP(STATE_SIZE, 64, ACTION_SIZE)

    # dual critics, target critics
    critics = nn.ModuleList(MLP(STATE_SIZE, 64, ACTION_SIZE) for _ in range(2))
    target_critics = deepcopy(critics).requires_grad_(False)
    encoder = nn.Identity()
    decoder = None
    transition = None

    if autoencoder:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 800_000)
            observer = ObservationAutoencoder()
        if encoder_checkpoint is not None:
            observer.load_state_dict(torch.load(
                encoder_checkpoint, map_location="cpu", weights_only=True,
            ))
        encoder, decoder = observer.encoder, observer.decoder
        reconstruction_optimizer = torch.optim.Adam([
            {"params": encoder.parameters()},
            {"params": decoder.parameters(), "weight_decay": 1e-7},
        ], lr=1e-3)
        if transition_weight > 0:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed + 900_000)
                transition = GaussianLatent(STATE_SIZE + ACTION_SIZE)
            reconstruction_optimizer.add_param_group({"params": transition.parameters()})
    target_encoder = deepcopy(encoder).requires_grad_(False)

    actor_optimizer = torch.optim.Adam(actor.parameters(), lr=1e-3)
    critic_optimizer = torch.optim.Adam(
        list(critics.parameters()) + list(encoder.parameters()), lr=1e-3,
    )
    log_alpha = torch.tensor(np.log(0.1), dtype=torch.float32, requires_grad=True)
    alpha_optimizer = torch.optim.Adam([log_alpha], lr=1e-4, betas=(0.5, 0.999))
    target_entropy = 0.98 * np.log(ACTION_SIZE)

    capacity = 1_000_000
    states = np.empty((capacity, STATE_SIZE), dtype=np.float32)
    next_states = np.empty_like(states)
    actions = np.empty(capacity, dtype=np.int64)
    rewards = np.empty(capacity, dtype=np.float32)
    terminals = np.empty(capacity, dtype=np.float32)

    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    env = gym.make("CartPole-v1")
    returns = []
    episode_return = 0
    try:
        obs, _ = env.reset(seed=seed)
        env.action_space.seed(seed)
        with open(out_csv, "w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["step", "episode", "reward", "alpha", "reconstruction_loss",
                             "mean_transition_kl", "mean_bonus"])
            kl_sum = bonus_sum = updates = 0
            reconstruction_loss = None

            for step in range(1, steps + 1):
                if step <= 1000:
                    action = env.action_space.sample()
                else:
                    with torch.no_grad():
                        logits = actor(encoder(torch.as_tensor(obs)))
                        action = torch.distributions.Categorical(logits=logits).sample().item()

                next_obs, reward, terminated, truncated, _ = env.step(action)
                position = (step - 1) % capacity
                states[position] = obs
                next_states[position] = next_obs
                actions[position] = action
                rewards[position] = reward
                terminals[position] = terminated

                obs = next_obs
                episode_return += reward

                if step > 1000:
                    batch = rng.integers(min(step, capacity), size=128)
                    x = torch.from_numpy(states[batch])
                    x_next = torch.from_numpy(next_states[batch])
                    taken = torch.from_numpy(actions[batch]).unsqueeze(1)
                    r = torch.from_numpy(rewards[batch])
                    done = torch.from_numpy(terminals[batch])
                    alpha = log_alpha.detach().exp()

                    latent = encoder(x)
                    if transition is not None:
                        action_features = F.one_hot(taken.squeeze(1), ACTION_SIZE).to(x.dtype)
                    with torch.no_grad():
                        next_log_policy = F.log_softmax(actor(encoder(x_next)), dim=1)
                        next_target_state = target_encoder(x_next)
                        next_q = torch.minimum(
                            target_critics[0](next_target_state), target_critics[1](next_target_state),
                        )
                        next_value = (next_log_policy.exp() * (next_q - alpha * next_log_policy)).sum(1)
                        target = r + 0.99 * (1 - done) * next_value
                        if epistemic_weight > 0:
                            prior = transition.distribution(torch.cat((latent, action_features), dim=1))
                            kl = torch.distributions.kl_divergence(encoder.distribution(x_next), prior)
                            bonus = epistemic_weight * kl.sum(1)
                            target = target + bonus
                            bonus_sum += bonus.mean().item()

                    critic_loss = sum(
                        F.mse_loss(q(latent).gather(1, taken).squeeze(1), target)
                        for q in critics
                    )
                    critic_optimizer.zero_grad()
                    critic_loss.backward()
                    critic_optimizer.step()

                    if step % 2 == 0:
                        with torch.no_grad():
                            latent = encoder(x)
                            q_values = torch.minimum(critics[0](latent), critics[1](latent))
                        log_policy = F.log_softmax(actor(latent), dim=1)
                        policy = log_policy.exp()
                        actor_loss = (policy * (alpha * log_policy - q_values)).sum(1).mean()
                        actor_optimizer.zero_grad()
                        actor_loss.backward()
                        actor_optimizer.step()

                        entropy = -(policy.detach() * log_policy.detach()).sum(1).mean()
                        alpha_loss = log_alpha.exp() * (entropy - target_entropy)
                        alpha_optimizer.zero_grad()
                        alpha_loss.backward()
                        alpha_optimizer.step()

                        with torch.no_grad():
                            for target_weight, weight in zip(target_critics.parameters(), critics.parameters()):
                                target_weight.lerp_(weight, 0.01)
                            for target_weight, weight in zip(target_encoder.parameters(), encoder.parameters()):
                                target_weight.lerp_(weight, 0.05)

                    if decoder is not None:
                        posterior = encoder.distribution(x)
                        latent = posterior.rsample()
                        reconstruction = F.mse_loss(decoder(latent), x)
                        latent_penalty = 0.5 * posterior.loc.square().sum(1).mean()
                        loss = reconstruction + 1e-6 * latent_penalty

                        if transition is not None:
                            prior_next = transition.distribution(
                                torch.cat((posterior.loc, action_features), dim=1)
                            )
                            posterior_next = encoder.distribution(x_next)
                            transition_kl = torch.distributions.kl_divergence(
                                posterior_next, prior_next,
                            ).sum(1).mean()
                            loss = loss + transition_weight * transition_kl
                            kl_sum += transition_kl.item()
                            updates += 1

                        reconstruction_optimizer.zero_grad()
                        loss.backward()
                        reconstruction_optimizer.step()
                        reconstruction_loss = reconstruction.detach().item()

                if terminated or truncated:
                    returns.append(episode_return)
                    writer.writerow([
                        step, len(returns), episode_return, log_alpha.detach().exp().item(),
                        reconstruction_loss,
                        kl_sum / updates if updates else None,
                        bonus_sum / updates if updates else None,
                    ])
                    kl_sum = bonus_sum = updates = 0
                    stream.flush()
                    episode_return = 0
                    obs, _ = env.reset()
    finally:
        env.close()

    return returns


def parse_args():
    parser = argparse.ArgumentParser(description="Train discrete SAC on CartPole")
    parser.add_argument("--sac", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--steps", type=int, default=50000, help="Environment interactions")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-csv")
    parser.add_argument("--autoencoder", action="store_true", help="Train and use an observation autoencoder")
    parser.add_argument("--encoder-checkpoint")
    parser.add_argument("--transition-weight", type=float, default=0.0)
    parser.add_argument("--epistemic-weight", type=float, default=0.0)
    args = parser.parse_args()

    if not np.isfinite(args.transition_weight) or args.transition_weight < 0:
        parser.error("--transition-weight must be finite and nonnegative")
    if args.transition_weight > 0 and not args.autoencoder:
        parser.error("--transition-weight requires --autoencoder")
    if not np.isfinite(args.epistemic_weight) or args.epistemic_weight < 0:
        parser.error("--epistemic-weight must be finite and nonnegative")
    if args.epistemic_weight > 0 and not args.transition_weight:
        parser.error("--epistemic-weight requires a positive --transition-weight")
    if args.encoder_checkpoint is not None and not args.autoencoder:
        parser.error("--encoder-checkpoint requires --autoencoder")
    if args.out_csv is None and args.epistemic_weight > 0:
        args.out_csv = "runs/cartpole_epistemic.csv"
    if args.out_csv is None:
        args.out_csv = "runs/cartpole_sac_ae.csv" if args.autoencoder else "runs/cartpole_sac.csv"
    return args


if __name__ == "__main__":
    args = parse_args()
    rewards = train_sac(
        args.steps, args.seed, args.autoencoder, args.encoder_checkpoint,
        args.out_csv, transition_weight=args.transition_weight, epistemic_weight=args.epistemic_weight,
    )
    print({
        "final_avg50": float(np.mean(rewards[-50:])) if rewards else None,
        "best": int(max(rewards)) if rewards else 0,
        "episodes": len(rewards),
        "csv": args.out_csv,
    })
