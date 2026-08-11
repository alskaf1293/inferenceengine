from __future__ import annotations

import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cartpole_common import (
    ACTION_SIZE,
    BATCH_SIZE,
    STATE_SIZE,
    History,
    sample_action_from_probs,
    set_seed,
    softmax_np,
)


class BPMLP(nn.Module):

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

class BPValueModel:

    def __init__(self, hidden: int, lr: float, discount: float, seed: int, device: torch.device):
        set_seed(seed)
        self.device = device
        self.discount = discount
        self.net = BPMLP(STATE_SIZE, hidden, ACTION_SIZE).to(device)
        self.target_net = BPMLP(STATE_SIZE, hidden, ACTION_SIZE).to(device)
        self.target_net.load_state_dict(self.net.state_dict())
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.last_loss = 0.0

    # give me action values for these states
    def predict_np(self, states: np.ndarray, target: bool=False) -> np.ndarray:
        model = self.target_net if target else self.net
        x = torch.as_tensor(np.asarray(states, dtype=np.float32), device=self.device)
        if x.ndim == 1:
            x = x.unsqueeze(0)
        with torch.no_grad():
            y = model(x).cpu().numpy()
        return y

    # copies the live value network's weights into the target value network
    def sync_target(self) -> None:
        self.target_net.load_state_dict(self.net.state_dict())

    # replay_update() trains the value model using old experience from replay memory
    # the replay memory stores transitions (state, action, reward, next_state, done)
    # the goal is to teach the value model:
    # value(state, action_taken) = reward + discount * expected_value(next_state)
    def replay_update(self, memory: list[tuple[np.ndarray, int, float, np.ndarray, bool]], policy_model: 'PolicyModel') -> float:
        if not memory:
            return 0.0
        batch_size = min(BATCH_SIZE, len(memory))
        minibatch = random.sample(memory, batch_size)
        states = np.stack([item[0] for item in minibatch]).astype(np.float32)
        next_states = np.stack([item[3] for item in minibatch]).astype(np.float32)
        actions = np.asarray([item[1] for item in minibatch], dtype=np.int64)
        rewards = np.asarray([item[2] for item in minibatch], dtype=np.float32)
        dones = np.asarray([item[4] for item in minibatch], dtype=np.bool_)
        x = torch.as_tensor(states, device=self.device)
        with torch.no_grad():
            next_policy = policy_model.probs_np(next_states)
            next_values = self.predict_np(next_states, target=True)
            targets = rewards + (~dones).astype(np.float32) * self.discount * np.sum(next_policy * next_values, axis=1)
            y = self.predict_np(states, target=False)
            y[np.arange(batch_size), actions] = targets
            y_t = torch.as_tensor(y, device=self.device)
        qhats = self.net(x)
        loss = F.mse_loss(qhats, y_t)
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        self.last_loss = float(loss.detach().cpu().item())
        return self.last_loss

class BPTransitionModel:
    """Learned p_phi(s_next | s, a) for the fuller AIF loop.

    CartPole exposes state directly as observation, so this first transition
    model operates in observed-state space. It is deliberately small and
    separate from value/policy so the existing runner stays intact.
    """

    def __init__(self, hidden: int, lr: float, seed: int, device: torch.device):
        set_seed(seed)
        self.device = device
        self.net = BPMLP(STATE_SIZE + ACTION_SIZE, hidden, STATE_SIZE).to(device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.last_loss = 0.0

    def _features_np(self, states: np.ndarray, actions: np.ndarray) -> np.ndarray:
        state_arr = np.asarray(states, dtype=np.float32)
        if state_arr.ndim == 1:
            state_arr = state_arr[None, :]
        action_arr = np.asarray(actions, dtype=np.int64).reshape(-1)
        if action_arr.shape[0] == 1 and state_arr.shape[0] > 1:
            action_arr = np.full(state_arr.shape[0], int(action_arr[0]), dtype=np.int64)
        if action_arr.shape[0] != state_arr.shape[0]:
            raise ValueError("actions must have one entry per state")
        action_oh = np.zeros((state_arr.shape[0], ACTION_SIZE), dtype=np.float32)
        action_oh[np.arange(state_arr.shape[0]), action_arr] = 1.0
        return np.concatenate([state_arr, action_oh], axis=1)

    def predict_np(self, states: np.ndarray, actions: np.ndarray | int) -> np.ndarray:
        feats = self._features_np(states, np.asarray(actions))
        x = torch.as_tensor(feats, device=self.device)
        with torch.no_grad():
            return self.net(x).detach().cpu().numpy()

    def learn_single(self, state: np.ndarray, action: int, next_state: np.ndarray) -> float:
        feats = self._features_np(np.asarray(state, dtype=np.float32), np.asarray([action]))
        x = torch.as_tensor(feats, device=self.device)
        y = torch.as_tensor(np.asarray(next_state, dtype=np.float32)[None, :], device=self.device)
        pred = self.net(x)
        loss = F.mse_loss(pred, y)
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        self.last_loss = float(loss.detach().cpu().item())
        return self.last_loss

class BPPolicyModel:

    def __init__(self, hidden: int, lr: float, seed: int, device: torch.device):
        set_seed(seed)
        self.device = device
        self.net = BPMLP(STATE_SIZE, hidden, ACTION_SIZE).to(device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.last_loss = 0.0

    def logits_np(self, states: np.ndarray) -> np.ndarray:
        x = torch.as_tensor(np.asarray(states, dtype=np.float32), device=self.device)
        if x.ndim == 1:
            x = x.unsqueeze(0)
        with torch.no_grad():
            y = self.net(x).cpu().numpy()
        return y

    def probs_np(self, states: np.ndarray) -> np.ndarray:
        logits = self.logits_np(states)
        if logits.ndim == 1:
            logits = logits[None, :]
        return np.stack([softmax_np(row) for row in logits], axis=0)

    def sample_action(self, state: np.ndarray) -> int:
        x = torch.as_tensor(np.asarray(state, dtype=np.float32), device=self.device).unsqueeze(0)
        probs = F.softmax(self.net(x), dim=1).squeeze(0)
        return sample_action_from_probs(probs)

    def update_histories(self, histories: list[History], value_model: object) -> float:
        losses = []
        for hist in histories:
            if not hist.states:
                continue
            states = np.asarray(hist.states, dtype=np.float32)
            states_t = torch.as_tensor(states, device=self.device)
            p = F.softmax(self.net(states_t), dim=1)
            with torch.no_grad():
                v = torch.as_tensor(value_model.predict_np(states), dtype=torch.float32, device=self.device)
            losses.append(-(p * F.log_softmax(v, dim=1)).sum(dim=1).mean())
        if not losses:
            self.last_loss = 0.0
            return 0.0
        loss = torch.stack(losses).mean()
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        self.last_loss = float(loss.detach().cpu().item())
        return self.last_loss
