import argparse
from collections import deque
from copy import deepcopy

import gymnasium as gym
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def network(inputs, actions):
    return nn.Sequential(
        nn.Linear(inputs, 64), nn.ReLU(),
        nn.Linear(64, 64), nn.ReLU(),
        nn.Linear(64, actions),
    )

class WorldModel(nn.Module):
    def __init__(self, observations, actions, hidden=64, latent=8):
        super().__init__()
        self.hidden = hidden
        self.actions = actions
        self.posterior = network(observations + hidden, 2 * latent)
        self.prior = network(hidden + actions, 2 * latent)
        self.decoder = network(hidden + latent, observations)
        self.lstm = nn.LSTMCell(observations + actions + latent, hidden)

    def initial(self, obs):
        zeros = obs.new_zeros(obs.shape[0], self.hidden)
        return zeros, zeros.clone()

    def observe(self, obs, action, state, deterministic=False):
        hidden, _ = state

        def normal(parameters):
            mean, scale = parameters.chunk(2, dim=-1)
            return torch.distributions.Normal(mean, F.softplus(scale) + 1e-3)

        posterior = normal(self.posterior(torch.cat((obs, hidden), dim=-1)))
        prior = normal(self.prior(torch.cat((hidden, action), dim=-1)))
        latent = posterior.mean if deterministic else posterior.rsample()

        prediction = self.decoder(torch.cat((hidden, latent), dim=-1))
        reconstruction = 0.5 * (prediction - obs).square().sum(dim=-1)
        transition_kl = torch.distributions.kl_divergence(posterior, prior).sum(dim=-1)
        state = self.lstm(torch.cat((obs, action, latent), dim=-1), state)
        return state, reconstruction + transition_kl

    def unroll(self, obs, previous_actions, valid, deterministic=False, state=None):
        if state is None:
            state = self.initial(obs[:, 0])
        losses = []
        for time in range(obs.shape[1]):
            state, loss = self.observe(
                obs[:, time], previous_actions[:, time], state, deterministic
            )
            keep = valid[:, time, None]
            state = tuple(torch.where(keep, value, 0.0) for value in state)
            losses.append(loss)

        return state, torch.stack(losses, dim=1)[valid].mean()

@torch.no_grad()
def evaluate(actor, seed):
    env = gym.make("CartPole-v1")
    scores = []
    try:
        for offset in range(20):
            obs, _ = env.reset(seed=seed + offset)
            score = 0
            while True:
                action = actor(torch.as_tensor(obs)).argmax().item()
                obs, reward, terminated, truncated, _ = env.step(action)
                score += reward
                if terminated or truncated:
                    break
            scores.append(score)
    finally:
        env.close()
    return np.mean(scores)


def train(steps, seed, alpha):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    env = gym.make("CartPole-v1")
    obs, _ = env.reset(seed=seed)
    env.action_space.seed(seed)

    actions = env.action_space.n
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed + 1)
        model = WorldModel(obs.size, actions)
    model_optimizer = torch.optim.Adam(model.parameters(), lr=0.0008)
    model_rng = np.random.default_rng(seed + 1)
    actor = network(obs.size, actions)
    q1 = network(obs.size, actions)
    q2 = network(obs.size, actions)
    target1 = deepcopy(q1).requires_grad_(False)
    target2 = deepcopy(q2).requires_grad_(False)
    actor_optimizer = torch.optim.Adam(actor.parameters(), lr=0.001)
    critic_optimizer = torch.optim.Adam(
        list(q1.parameters()) + list(q2.parameters()), lr=0.001
    )

    capacity = 100_000
    episode_ids = np.full(capacity, -1, dtype=np.int64)
    previous_actions = np.zeros((capacity, actions), dtype=np.float32)
    previous_action = np.zeros(actions, dtype=np.float32)
    episode_id = 0
    states = np.empty((capacity, obs.size), dtype=np.float32)
    next_states = np.empty_like(states)
    taken = np.empty(capacity, dtype=np.int64)
    rewards = np.empty(capacity, dtype=np.float32)
    terminal = np.empty(capacity, dtype=np.float32)

    recent = deque(maxlen=50)
    episode_return = 0.0
    try:
        for step in range(1, steps + 1):
            if step <= 1000:
                action = env.action_space.sample()
            else:
                with torch.no_grad():
                    logits = actor(torch.as_tensor(obs))
                    action = torch.distributions.Categorical(logits=logits).sample().item()

            next_obs, reward, terminated, truncated, _ = env.step(action)
            index = (step - 1) % capacity
            episode_ids[index] = episode_id
            previous_actions[index] = previous_action
            previous_action.fill(0)
            previous_action[action] = 1
            states[index] = obs
            next_states[index] = next_obs
            taken[index] = action
            rewards[index] = reward
            terminal[index] = terminated
            episode_return += reward

            obs = next_obs
            if terminated or truncated:
                recent.append(episode_return)
                episode_return = 0.0
                obs, _ = env.reset()
                episode_id += 1
                previous_action.fill(0)

            if step >= 1000:
                batch = rng.integers(min(step, capacity), size=128)
                x = torch.from_numpy(states[batch])
                x_next = torch.from_numpy(next_states[batch])
                a = torch.from_numpy(taken[batch]).unsqueeze(1)
                r = torch.from_numpy(rewards[batch])
                done = torch.from_numpy(terminal[batch])

                with torch.no_grad():
                    next_logp = F.log_softmax(actor(x_next), dim=-1)
                    next_q = torch.minimum(target1(x_next), target2(x_next))
                    next_value = (next_logp.exp() * (next_q - alpha * next_logp)).sum(-1)
                    y = r + 0.99 * (1 - done) * next_value

                q1_taken = q1(x).gather(1, a).squeeze(1)
                q2_taken = q2(x).gather(1, a).squeeze(1)
                critic_loss = F.mse_loss(q1_taken, y) + F.mse_loss(q2_taken, y)
                critic_optimizer.zero_grad()
                critic_loss.backward()
                critic_optimizer.step()

                with torch.no_grad():
                    q = torch.minimum(q1(x), q2(x))
                logp = F.log_softmax(actor(x), dim=-1)
                actor_loss = (logp.exp() * (alpha * logp - q)).sum(-1).mean()
                actor_optimizer.zero_grad()
                actor_loss.backward()
                actor_optimizer.step()

                with torch.no_grad():
                    for live, target in ((q1, target1), (q2, target2)):
                        for source, destination in zip(live.parameters(), target.parameters()):
                            destination.lerp_(source, 0.01)

            if step >= 1000 and step % 4 == 0:
                oldest = max(0, step - capacity)
                endpoints = model_rng.integers(oldest, step, size=8)
                positions = endpoints[:, None] - np.arange(79, -1, -1)
                indices = positions % capacity
                last = endpoints % capacity

                valid = (positions >= oldest) & (
                    episode_ids[indices] == episode_ids[last, None]
                )
                indices = np.where(valid, indices, last[:, None])

                readings = torch.from_numpy(states[indices])
                actions_before = torch.from_numpy(previous_actions[indices])
                mask = torch.from_numpy(valid)

                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(seed + step)
                    with torch.no_grad():
                        state = model.initial(readings[:, 0])
                        for time in range(64):
                            state, _ = model.observe(
                                readings[:, time], actions_before[:, time], state,
                                deterministic=True,
                            )
                            keep = mask[:, time, None]
                            state = tuple(torch.where(keep, value, 0.0) for value in state)

                    _, model_loss = model.unroll(
                        readings[:, 64:],
                        actions_before[:, 64:],
                        mask[:, 64:],
                        state=state,
                    )

                model_optimizer.zero_grad()
                model_loss.backward()
                model_optimizer.step()

            if step % 5000 == 0 or step == steps:
                train_mean = np.mean(recent) if recent else float("nan")
                eval_mean = evaluate(actor, seed + 10_000)
                print(f"step {step:>7}  train last 50 {train_mean:6.1f}  eval {eval_mean:6.1f}", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--alpha", type=float, default=0.1)
    args = parser.parse_args()
    train(args.steps, args.seed, args.alpha)