from __future__ import annotations

import argparse
import csv
import os
import random
from diagnostics import *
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

# history dataclass
@dataclass
class History:
    nS: int
    nA: int
    gamma: float
    states: list[np.ndarray] = field(default_factory=list)
    actions: list[int] = field(default_factory=list)
    rewards: list[float] = field(default_factory=list)

# standard Pytorch multi-layer perceptron model; enough capacity for Cartpole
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
        

# seed function
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def sample_action(probs: torch.Tensor) -> int:
    return int(torch.multinomial(probs, num_samples=1).item())

# computes D_KL(policynet(a | s) || p(a|s)) over training samples given by history
# was previously a cross entropy term between policynet and p(a|s)
def policy_loss(observations, policynet, critic, device):
    states = torch.as_tensor(
        np.asarray(observations, dtype=np.float32), device=device
    )
    log_policy = F.log_softmax(policynet(states), dim=1)
    policy = log_policy.exp()

    with torch.no_grad():
        log_preference = F.log_softmax(critic(states), dim=1)

    return (policy * (log_policy - log_preference)).sum(dim=1).mean()


# instantiates MLPs to create the observation model which is the combined encoder/decoder
class ObservationAutoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = MLP(STATE_SIZE, 128, STATE_SIZE)
        self.decoder = MLP(STATE_SIZE, 128, STATE_SIZE)
        self.posterior_log_std = nn.Parameter(torch.zeros(STATE_SIZE))

    def forward(self, observations):
        return self.decoder(self.encoder(observations))

def fixed_head(head, latent):
    weights = {name: param.detach() for name, param in head.named_parameters()}
    return torch.func.functional_call(head, weights, (latent,))

# computes D_KL( prior || posterior ) over the transition model
def latent_distributions(observer, transition, x, x_next, actions):
    # encodes observation to latent
    latent = observer.encoder(x)

    # action input that's one hot
    action_input = F.one_hot(actions, ACTION_SIZE).to(latent.dtype)

    # distribution over the next latent
    mean, log_std = transition(
        torch.cat((latent, action_input), dim=1)
    ).chunk(2, dim=1)

    # p(s_{t+1} | s_t, a_t) : the current belief of the next latent given the current latent and action
    prior = torch.distributions.Normal(mean, log_std.clamp(-5, 2).exp())

    # Q_θ(s|o)(o_{t+1}) : feed the next observation through the encoder
    posterior = torch.distributions.Normal(
        observer.encoder(x_next),
        observer.posterior_log_std.clamp(-5, 2).exp(),
    )
    return posterior, prior

def train_observer(observer, optimizer, observations, next_observations,
                   actions, transition=None, actor_head=None, critic_head=None):
    batch = torch.cat((observations, next_observations), dim=0)
    reconstruction_loss = F.mse_loss(observer(batch), batch)
    loss = reconstruction_loss

    if transition is not None:
        posterior, prior = latent_distributions(
            observer, transition, observations, next_observations, actions
        )
        transition_loss = torch.distributions.kl_divergence(
            posterior, prior
        ).sum(dim=1).mean()

        next_latent = posterior.rsample()
        reconstruction_loss = 0.5 * (
            observer.decoder(next_latent) - next_observations
        ).square().sum(dim=1).mean()
        log_policy = F.log_softmax(fixed_head(actor_head, next_latent), dim=1)
        log_preference = F.log_softmax(fixed_head(critic_head, next_latent), dim=1)
        action_kl = (
            log_policy.exp() * (log_policy - log_preference)
        ).sum(dim=1).mean()

        loss = reconstruction_loss + transition_loss + action_kl

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return reconstruction_loss.item()

def train_from_replay(memory, critic, target_critic, policynet,
                       critic_optimizer, discount, device, observer=None,
                       observer_optimizer=None, transition=None):
    if not memory:
        return 0.0, None

    batch_size = min(BATCH_SIZE, len(memory))
    minibatch = random.sample(memory, batch_size)

    states = np.stack([item[0] for item in minibatch]).astype(np.float32)
    next_states = np.stack([item[3] for item in minibatch]).astype(np.float32)
    actions = np.asarray([item[1] for item in minibatch], dtype=np.int64)
    rewards = np.asarray([item[2] for item in minibatch], dtype=np.float32)
    dones = np.asarray([item[4] for item in minibatch], dtype=np.bool_)

    # converts previous np arrays to torch tensors
    x = torch.as_tensor(states, device=device)
    x_next = torch.as_tensor(next_states, device=device)
    rewards_t = torch.as_tensor(rewards, device=device)
    actions_t = torch.as_tensor(actions, device=device)
    dones_t = torch.as_tensor(dones, device=device)

    with torch.no_grad():
        # computes Q(a | s)
        next_policy = F.softmax(policynet(x_next), dim=1)

        # computes G(s_{t+1}, a)
        next_action_scores = target_critic(x_next)

        # computes E_{Q(a | s)}[G(s_{t+1}, a)]
        next_score = (next_policy * next_action_scores).sum(dim=1)

        # \hat{G} = r_t + (1-done) \gamma E_{Q(a | s)}[G(s_{t+1}, a)]
        targets = rewards_t + (~dones_t).float() * discount * next_score

        # information gain term
        posterior, prior = latent_distributions(
            observer, transition, x, x_next, actions_t
        )
        information_gain = torch.distributions.kl_divergence(
            posterior, prior
        ).sum(dim=1)
        # targets = targets + information_gain 

        y = critic(x).clone()
        y[torch.arange(batch_size, device=device), actions_t] = targets

    qhats = critic(x)
    loss = F.mse_loss(qhats, y)
    critic_optimizer.zero_grad()
    loss.backward()
    critic_optimizer.step()
    observer_loss = None

    # trains encoder/decoder, through vae, transition kl, action kl loss
    if observer is not None:
        observer_loss = train_observer(
            observer, observer_optimizer, x, x_next, actions_t, transition,
            actor_head=policynet[1] if transition is not None else None,
            critic_head=critic[1] if transition is not None else None,
        )
    return loss.item(), observer_loss

@torch.no_grad()
def update_target(live, target, rate):
    for live_weight, target_weight in zip(live.parameters(), target.parameters()):
        target_weight.lerp_(live_weight, rate)

def main(
    episodes=15000,
    hidden=100,
    discount=0.99,
    lr_policy=0.001,
    lr_critic=0.001,
    infotime=50,
    seed=42,
    out_csv='runs/cartpole_millidge_bp.csv',
    train_autoencoder=False,
    load_autoencoder=None,
):
    set_seed(seed)
    device = torch.device('cpu')
    env = gym.make("CartPole-v1")
    env.reset(seed=seed)
    actor_replay_rng = random.Random(seed)

    critic = MLP(STATE_SIZE, hidden, ACTION_SIZE).to(device)
    policynet = MLP(STATE_SIZE, hidden, ACTION_SIZE).to(device)
    target_critic = MLP(STATE_SIZE, hidden, ACTION_SIZE).to(device)
    target_critic.load_state_dict(critic.state_dict())

    actor_optimizer = torch.optim.Adam(
        list(critic.parameters()) + list(policynet.parameters()), lr=lr_policy
    )
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=lr_critic)

    observer = None
    observer_optimizer = None

    if load_autoencoder is not None:
        reconstructor = ObservationAutoencoder().to(device)
        checkpoint = load_autoencoder_checkpoint(load_autoencoder, reconstructor, device)
        reconstructor.train(train_autoencoder)
        reconstructor.requires_grad_(train_autoencoder)

        encoder = reconstructor.encoder
        target_encoder = deepcopy(encoder).eval().requires_grad_(False)
        policynet = nn.Sequential(encoder, policynet)
        critic = nn.Sequential(encoder, critic)
        target_critic = nn.Sequential(target_encoder, target_critic)

        if train_autoencoder:
            observer = reconstructor
            critic_optimizer.add_param_group({"params": encoder.parameters()})
    elif train_autoencoder:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 800_000)
            observer = ObservationAutoencoder().to(device)

    if observer is not None:
        observer_optimizer = torch.optim.Adam(observer.parameters(), lr=3e-4)

    transition = None
    if load_autoencoder is not None and train_autoencoder:
        with torch.random.fork_rng(devices=[]):
            transition = MLP(STATE_SIZE + ACTION_SIZE, 128, 2 * STATE_SIZE).to(device)
        observer_optimizer.add_param_group({"params": transition.parameters()})
        restore_training_models(checkpoint, policynet, critic, transition, target_critic)
            
    avgreward = 0.0
    ep_rewards: list[int] = []
    plosses: list[float] = []
    critic_losses: list[float] = []
    memory: list[tuple[np.ndarray, int, float, np.ndarray, bool]] = []

    diagnostics = None
    if transition is not None:
        diagnostics = TrainingDiagnostics(out_csv, latent_distributions)

    os.makedirs(os.path.dirname(out_csv) or '.', exist_ok=True)

    if diagnostics is not None:
        diagnostics.trace_updates(
            out_csv, policynet, critic, device,
            actor=actor_optimizer, critic=critic_optimizer,
            observer=observer_optimizer,
        )
    with open(out_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        columns = ['episode', 'reward', 'avg_reward_ema', 'policy_loss', 'critic_loss']
        if train_autoencoder:
            columns.append('reconstruction_loss')
        writer.writerow(columns)

        ordinary_errors = []
        before_fall_errors = []

        # episode loop
        for episode in range(1, episodes + 1):
            obs, _ = env.reset()
            state = np.asarray(obs, dtype=np.float32)
            episode_rewards = 0
            history = History(STATE_SIZE, ACTION_SIZE, discount)

            capture_episode = diagnostics is not None and diagnostics.start_episode(episode)

            # environment loop (just experience collecting under the current policy, no training happens here)
            for _ in range(10000):
                state_t = torch.as_tensor(state, device=device).unsqueeze(0)
                probs = F.softmax(policynet(state_t), dim=1).squeeze(0)
                action = sample_action(probs)

                obs, reward, terminated, truncated, _ = env.step(action)
                next_state = np.asarray(obs, dtype=np.float32)
                # reward = max(0.0, float(np.cos(next_state[2])))

                done = bool(terminated or truncated)

                if capture_episode:
                    diagnostics.capture_step(
                        observer, transition, critic, state_t, next_state,
                        probs, action, terminated,
                    )                

                history.states.append(state.copy())
                history.actions.append(action)
                history.rewards.append(float(reward))

                if len(memory) == MEM_SIZE:
                    del memory[0]
                memory.append(
                    (state.copy(), action, float(reward), next_state.copy(), bool(terminated))
                )

                state = next_state
                episode_rewards += reward
                if done:
                    break

            avgreward = 0.1 * episode_rewards + 0.9 * avgreward

            if episode % infotime == 0:
                print(f'(episode:{episode}, avgreward:{avgreward})')

            # updates policy
            if episode % 5 == 0:
                batch = actor_replay_rng.sample(memory, min(BATCH_SIZE, len(memory)))
                observations = [transition[0] for transition in batch]
                ploss = policy_loss(observations, policynet, critic, device)
                actor_optimizer.zero_grad()
                ploss.backward()
                actor_optimizer.step()
            else:
                ploss = policy_loss(history.states, policynet, critic, device)

            # updates critic, encoder/decoder, transition
            critic_loss, observer_loss = train_from_replay(
                memory, critic, target_critic, policynet, critic_optimizer,
                discount, device, observer, observer_optimizer, transition,
            )

            # if transition asks if we're running the five network setup
            if transition is not None:
                update_target(critic[0], target_critic[0], 0.05)
                update_target(critic[1], target_critic[1], 0.02)

            # prints how much encoder changes
            if diagnostics is not None:
                diagnostics.record_probes(
                    episode, history.states, encoder, policynet, critic, device
                )

            ep_rewards.append(episode_rewards)
            plosses.append(float(ploss.detach().cpu().item()))
            critic_losses.append(critic_loss)
            row = [episode, episode_rewards, avgreward, plosses[-1], critic_loss]
            if train_autoencoder:
                row.append(observer_loss)
            writer.writerow(row)

            if capture_episode:
                diagnostics.publish_episode(episode)
    save_checkpoints(
        out_csv, observer, policynet, critic, transition, target_critic,
        loaded_autoencoder=load_autoencoder is not None,
    )

    if ordinary_errors and before_fall_errors:
        print("Order: cart position, cart speed, pole angle, pole angular speed")
        print("Ordinary steps:", np.mean(ordinary_errors, axis=0))
        print("Last five steps before termination:", np.mean(before_fall_errors, axis=0))

    env.close()

    # these are all lists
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
    ap.add_argument("--load-autoencoder", help="Load an autoencoder checkpoint or a full model bundle",)
    ap.add_argument("--train-autoencoder", action="store_true", help="Train the encoder and decoder during the run",)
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
        train_autoencoder=args.train_autoencoder,
        load_autoencoder=args.load_autoencoder,
    )
    print({
        'final_avg50': float(np.mean(rewards[-50:])) if len(rewards) >= 50 else float(np.mean(rewards)),
        'best': float(max(rewards)) if rewards else 0,
        'episodes': len(rewards),
        'csv': args.out_csv,
    })
