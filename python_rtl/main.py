"""
run_cartpole_millidge_bp.py — direct Python reproduction of Millidge's
DeepActiveInference/active_inference.jl CartPole baseline.

The controller uses raw observations. An optional autoencoder learns to
reconstruct observations from the same minibatch as the critic network.
"""
from __future__ import annotations

import argparse
import csv
import os
import random
from dataclasses import dataclass, field
from copy import deepcopy

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MEM_SIZE = 100000
BATCH_SIZE = 200
STATE_SIZE = 4
ACTION_SIZE = 2

@dataclass
class History:
    nS: int
    nA: int
    gamma: float
    states: list[np.ndarray] = field(default_factory=list)
    actions: list[int] = field(default_factory=list)
    rewards: list[float] = field(default_factory=list)


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int, out_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, out_dim)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for layer in (self.fc1, self.fc2):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.relu(self.fc1(x)))


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def sample_action(probs: torch.Tensor) -> int:
    return int(torch.multinomial(probs, num_samples=1).item())

# computes D_KL(policynet(a | s) || p(a|s)) over training samples given by history
# was previously a cross entropy term between policynet and p(a|s)
def history_policy_loss(history, policynet, critic, device):
    states = torch.as_tensor(
        np.asarray(history.states, dtype=np.float32), device=device
    )
    log_policy = F.log_softmax(policynet(states), dim=1)
    policy = log_policy.exp()

    with torch.no_grad():
        log_preference = F.log_softmax(critic(states), dim=1)

    return (policy * (log_policy - log_preference)).sum(dim=1).mean()


def mean_history_policy_loss(histories: list[History], policynet: MLP, critic: MLP,
                             device: torch.device) -> torch.Tensor:
    losses = [history_policy_loss(hist, policynet, critic, device) for hist in histories if hist.states]
    if not losses:
        return torch.zeros((), device=device)
    return torch.stack(losses).mean()


class ObservationAutoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = MLP(STATE_SIZE, 128, STATE_SIZE)
        self.decoder = MLP(STATE_SIZE, 128, STATE_SIZE)

    def forward(self, observations):
        return self.decoder(self.encoder(observations))


def train_observer(observer, optimizer, observations, next_observations):
    batch = torch.cat((observations, next_observations), dim=0)
    loss = F.mse_loss(observer(batch), batch)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()


def replay_expectation(memory, critic, target_critic, policynet,
                       critic_optimizer, discount, device, observer=None, observer_optimizer=None):
    if not memory:
        return 0.0, None

    batch_size = min(BATCH_SIZE, len(memory))
    minibatch = random.sample(memory, batch_size)

    states = np.stack([item[0] for item in minibatch]).astype(np.float32)
    next_states = np.stack([item[3] for item in minibatch]).astype(np.float32)
    actions = np.asarray([item[1] for item in minibatch], dtype=np.int64)
    rewards = np.asarray([item[2] for item in minibatch], dtype=np.float32)
    dones = np.asarray([item[4] for item in minibatch], dtype=np.bool_)

    x = torch.as_tensor(states, device=device)
    x_next = torch.as_tensor(next_states, device=device)
    rewards_t = torch.as_tensor(rewards, device=device)
    actions_t = torch.as_tensor(actions, device=device)
    dones_t = torch.as_tensor(dones, device=device)

    with torch.no_grad():
        log_next_policy = F.log_softmax(policynet(x_next), dim=1)
        next_policy = log_next_policy.exp()
        next_action_scores = target_critic(x_next)

        next_soft_score = (
            next_policy * (next_action_scores - log_next_policy)
        ).sum(dim=1)
        targets = rewards_t + (~dones_t).float() * discount * next_soft_score

        y = critic(x).detach().clone()
        y[torch.arange(batch_size, device=device), actions_t] = targets

    qhats = critic(x)
    loss = F.mse_loss(qhats, y)
    critic_optimizer.zero_grad()
    loss.backward()
    critic_optimizer.step()
    observer_loss = None
    if observer is not None:
        observer_loss = train_observer(observer, observer_optimizer, x, x_next)
    return loss.item(), observer_loss


def main(
    episodes=15000,
    hidden=100,
    discount=0.99,
    lr_policy=0.001,
    lr_critic=0.001,
    infotime=50,
    seed=42,
    out_csv='runs/cartpole_millidge_bp.csv',
    autoencoder=False,
    encoder_checkpoint=None,
):
    set_seed(seed)
    device = torch.device('cpu')
    env = gym.make('CartPole-v1')
    env.reset(seed=seed)

    critic = MLP(STATE_SIZE, hidden, ACTION_SIZE).to(device)
    policynet = MLP(STATE_SIZE, hidden, ACTION_SIZE).to(device)
    target_critic = MLP(STATE_SIZE, hidden, ACTION_SIZE).to(device)
    target_critic.load_state_dict(critic.state_dict())

    opt_p = torch.optim.Adam(
        list(critic.parameters()) + list(policynet.parameters()), lr=lr_policy
    )
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=lr_critic)

    observer = None
    observer_optimizer = None

    if encoder_checkpoint is not None:
        reconstructor = ObservationAutoencoder().to(device)
        reconstructor.load_state_dict(
            torch.load(encoder_checkpoint, map_location=device, weights_only=True)
        )
        reconstructor.train(autoencoder)
        reconstructor.requires_grad_(autoencoder)

        encoder = reconstructor.encoder
        target_encoder = deepcopy(encoder).eval().requires_grad_(False)
        policynet = nn.Sequential(encoder, policynet)
        critic = nn.Sequential(encoder, critic)
        target_critic = nn.Sequential(target_encoder, target_critic)

        if autoencoder:
            observer = reconstructor
            critic_optimizer.add_param_group({"params": encoder.parameters()})
    elif autoencoder:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 800_000)
            observer = ObservationAutoencoder().to(device)

    if observer is not None:
        observer_optimizer = torch.optim.Adam(observer.parameters(), lr=3e-4)

    avgreward = 0.0
    histories: list[History] = []
    ep_rewards: list[int] = []
    plosses: list[float] = []
    critic_losses: list[float] = []
    memory: list[tuple[np.ndarray, int, float, np.ndarray, bool]] = []

    os.makedirs(os.path.dirname(out_csv) or '.', exist_ok=True)
    with open(out_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        columns = ['episode', 'reward', 'avg_reward_ema', 'policy_loss', 'critic_loss']
        if autoencoder:
            columns.append('reconstruction_loss')
        writer.writerow(columns)

        ordinary_errors = []
        before_fall_errors = []
        probe_states = None
        previous_latents = None
        # episode loop
        for episode in range(1, episodes + 1):
            obs, _ = env.reset()
            state = np.asarray(obs, dtype=np.float32)
            episode_rewards = 0
            history = History(STATE_SIZE, ACTION_SIZE, discount)

            for _ in range(10000):
                state_t = torch.as_tensor(state, device=device).unsqueeze(0)
                probs = F.softmax(policynet(state_t), dim=1).squeeze(0)
                action = sample_action(probs)

                obs, reward, terminated, truncated, _ = env.step(action)
                next_state = np.asarray(obs, dtype=np.float32)
                done = bool(terminated or truncated)

                history.states.append(state.copy())
                history.actions.append(action)
                history.rewards.append(float(reward))

                if len(memory) == MEM_SIZE:
                    del memory[0]
                memory.append((state.copy(), action, float(reward), next_state.copy(), done))

                state = next_state
                episode_rewards += reward
                if done:
                    break

            if encoder_checkpoint is not None:
                states = torch.as_tensor(
                    np.asarray(history.states, dtype=np.float32), device=device
                )
                with torch.no_grad():
                    errors = (reconstructor(states) - states).abs().cpu().numpy()

                if terminated:
                    ordinary_errors.extend(errors[:-5])
                    before_fall_errors.extend(errors[-5:])
                else:
                    ordinary_errors.extend(errors)

            histories.append(history)
            avgreward = 0.1 * episode_rewards + 0.9 * avgreward

            if episode % infotime == 0:
                print(f'(episode:{episode}, avgreward:{avgreward})')

            if episode % 5 == 0:
                ploss = mean_history_policy_loss(histories, policynet, critic, device)
                opt_p.zero_grad()
                ploss.backward()
                opt_p.step()
                histories = []
            else:
                ploss = history_policy_loss(history, policynet, critic, device)

            if episode % 50 == 0:
                target_critic.load_state_dict(critic.state_dict())

            critic_loss, observer_loss = replay_expectation(
                memory, critic, target_critic, policynet, critic_optimizer, discount, device,
                observer, observer_optimizer,
            )

            # prints how much encoder changes
            if encoder_checkpoint is not None and autoencoder:
                if probe_states is None:
                    probe_states = torch.as_tensor(
                        np.asarray(history.states, dtype=np.float32), device=device
                    )

                if episode == 1 or episode % 50 == 0:
                    with torch.no_grad():
                        latents = encoder(probe_states)

                    if previous_latents is not None:
                        drift = (latents - previous_latents).abs().mean().item()
                        print(f"Episode {episode}, encoder drift: {drift:.6f}")

                    previous_latents = latents

            ep_rewards.append(int(episode_rewards))
            plosses.append(float(ploss.detach().cpu().item()))
            critic_losses.append(critic_loss)
            row = [episode, episode_rewards, avgreward, plosses[-1], critic_loss]
            if autoencoder:
                row.append(observer_loss)
            writer.writerow(row)

    # saves checkpoint files for encoder/decoder
    if observer is not None:
        if encoder_checkpoint is not None:
            torch.save(observer.state_dict(), "cartpole_autoencoder_adapted.pt")
        else:
            torch.save(observer.encoder.state_dict(), "cartpole_encoder.pt")
            torch.save(observer.state_dict(), "cartpole_autoencoder.pt")

    if ordinary_errors and before_fall_errors:
        print("Order: cart position, cart speed, pole angle, pole angular speed")
        print("Ordinary steps:", np.mean(ordinary_errors, axis=0))
        print("Last five steps before termination:", np.mean(before_fall_errors, axis=0))

    if encoder_checkpoint is None:
        torch.save(policynet.state_dict(), "cartpole_raw_policy.pt")

    env.close()

    return ep_rewards, plosses, critic_losses


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--episodes', type=int, default=15000)
    ap.add_argument('--hidden', type=int, default=100)
    ap.add_argument('--discount', type=float, default=0.99)
    ap.add_argument('--lr-policy', type=float, default=0.001)
    ap.add_argument('--lr-critic', type=float, default=0.001)
    ap.add_argument('--infotime', type=int, default=50)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--out-csv', default='runs/cartpole_millidge_bp.csv')
    ap.add_argument('--autoencoder', action='store_true', help='Train the replay observation autoencoder')
    ap.add_argument("--encoder-checkpoint")
    return ap.parse_args()


if __name__ == '__main__':
    args = parse_args()
    rewards, plosses, critic_losses = main(
        episodes=args.episodes,
        hidden=args.hidden,
        discount=args.discount,
        lr_policy=args.lr_policy,
        lr_critic=args.lr_critic,
        infotime=args.infotime,
        seed=args.seed,
        out_csv=args.out_csv,
        autoencoder=args.autoencoder,
        encoder_checkpoint=args.encoder_checkpoint,
    )
    print({
        'final_avg50': float(np.mean(rewards[-50:])) if len(rewards) >= 50 else float(np.mean(rewards)),
        'best': int(max(rewards)) if rewards else 0,
        'episodes': len(rewards),
        'csv': args.out_csv,
    })
