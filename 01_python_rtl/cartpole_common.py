from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch

MEM_SIZE = 100000
BATCH_SIZE = 200
STATE_SIZE = 4
ACTION_SIZE = 2


def as_float_list(values: np.ndarray) -> list[float]:
    return [float(v) for v in np.asarray(values, dtype=np.float64).reshape(-1)]

class History:
    nS: int
    nA: int
    gamma: float
    states: list[np.ndarray] = field(default_factory=list)
    actions: list[int] = field(default_factory=list)
    rewards: list[float] = field(default_factory=list)

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def select_device(name: str) -> torch.device:
    if name == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if name == 'cuda' and (not torch.cuda.is_available()):
        raise RuntimeError('Requested --device cuda, but torch.cuda.is_available() is false')
    return torch.device(name)

def sample_action_from_probs(probs: torch.Tensor) -> int:
    return int(torch.multinomial(probs, num_samples=1).item())

def softmax_np(logits: np.ndarray, beta: float=1.0) -> np.ndarray:
    z = beta * np.asarray(logits, dtype=np.float64)
    z = z - np.max(z)
    e = np.exp(z)
    return e / np.sum(e)

def one_hot_action(action: int) -> np.ndarray:
    out = np.zeros(ACTION_SIZE, dtype=np.float64)
    out[int(action)] = 1.0
    return out

def cartpole_target_logits(values: np.ndarray, smoothing: float = 0.02, clip: float = 5.0) -> np.ndarray:
    greedy = int(np.argmax(values))
    probs = np.full(ACTION_SIZE, smoothing / max(1, ACTION_SIZE - 1), dtype=np.float64)
    probs[greedy] = 1.0 - smoothing
    logits = np.log(np.clip(probs, 1e-06, 1.0))
    logits -= np.mean(logits)
    return np.clip(logits, -clip, clip)
