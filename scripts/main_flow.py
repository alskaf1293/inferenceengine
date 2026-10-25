#!/usr/bin/env python3
"""Generate and verify AVG RTL and the legacy five-role engine."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import time
import numpy as np
import torch
from torch.nn import functional as F
import copy
import queue
import threading
from dataclasses import asdict
import traceback
import re
import base64
import html
import io
import tempfile
import unittest
from unittest.mock import patch
import sys
from types import SimpleNamespace
from torch.distributions import MultivariateNormal
from gymnasium.wrappers import NormalizeObservation



from openlane_flow import (
    export_role_lefs,
    prepare_block_openlane,
    prepare_role_macro_parent_openlane,
    run_openlane_docker,
    run_orfs_direct_droute_parent,
    write_role_macro_manifest,
)


# PC and hardware reference support, retained from the former replication toolkit.
import argparse


import copy


import hashlib


import importlib.metadata


import json


from dataclasses import asdict


from pathlib import Path


from typing import Any


import numpy as np


import torch


import math


from collections import Counter


from torch.nn import functional as F


from torch.distributions import MultivariateNormal


import time


import csv


import shutil


import sys


import traceback


from dataclasses import asdict, dataclass


from torch import nn


PAPER_CONFIG = {
    "env": "Walker2d-v4",
    "actor_lr": 1.1e-5,
    "critic_lr": 7.7e-5,
    "adam_betas": [0.0, 0.999],
    "alpha": 0.3,
    "gamma": 0.99,
    "hidden_units": 256,
    "hyperparameter_search_seed": 122,
    "steps": 10_001_000,
    "seeds": 30,
}


@dataclass
class AVGConfig:
    obs_dim: int
    action_dim: int
    actor_lr: float = PAPER_CONFIG["actor_lr"]
    critic_lr: float = PAPER_CONFIG["critic_lr"]
    alpha: float = PAPER_CONFIG["alpha"]
    gamma: float = PAPER_CONFIG["gamma"]
    beta1: float = 0.0
    beta2: float = 0.999
    hidden_units: int = PAPER_CONFIG["hidden_units"]
    device: str = "cpu"


class RunningStats:
    def __init__(self) -> None:
        self.count = 0
        self.mean = np.float32(0.0)
        self.m2 = np.float32(0.0)

    def update(self, value: float) -> None:
        sample = np.float32(value)
        self.count += 1
        delta = sample - self.mean
        self.mean += delta / self.count
        self.m2 += delta * (sample - self.mean)

    @property
    def variance(self) -> float:
        return float(self.m2 / self.count) if self.count else 0.0


class TDErrorScaler:
    """Online return-based TD scaling used by the AVG reference implementation."""

    def __init__(self) -> None:
        self.reward = RunningStats()
        self.discount = RunningStats()
        self.return_squared = RunningStats()

    def update(self, reward: float, gamma: float, episode_return: float | None) -> None:
        self.reward.update(reward)
        self.discount.update(gamma)
        if episode_return is not None:
            self.return_squared.update(episode_return**2)

    @property
    def sigma(self) -> float:
        variance = max(
            self.reward.variance
            + self.discount.variance * float(self.return_squared.mean),
            1e-4,
        )
        if variance <= 0.01 and self.return_squared.count == 0:
            return 1.0
        return math.sqrt(variance)


def trace_tensor(trace: dict[str, Any] | None, name: str, value: torch.Tensor) -> torch.Tensor:
    """Observe an existing computation without changing its value or gradient."""
    if trace is not None:
        trace[name] = {"value": value.detach().cpu().clone(), "requires_grad": value.requires_grad}
        if value.requires_grad:
            def save_gradient(gradient: torch.Tensor) -> None:
                trace[name]["gradient"] = gradient.detach().cpu().clone()
            value.register_hook(save_gradient)
    return value


def _orthogonal_init(module: nn.Module) -> None:
    if isinstance(module, nn.Linear):
        nn.init.orthogonal_(module.weight)
        nn.init.zeros_(module.bias)


class Actor(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, hidden_units: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Linear(obs_dim, hidden_units),
            nn.LeakyReLU(),
            nn.Linear(hidden_units, hidden_units),
            nn.LeakyReLU(),
        )
        self.mean = nn.Linear(hidden_units, action_dim)
        self.log_std = nn.Linear(hidden_units, action_dim)
        self.apply(_orthogonal_init)

    def forward(self, obs: torch.Tensor, trace: dict[str, Any] | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        obs = trace_tensor(trace, "observation", obs)
        features = obs
        for index, layer in enumerate(self.features):
            features = trace_tensor(trace, f"features_{index}", layer(features))
        trace_tensor(trace, "features", features)
        norm = torch.linalg.vector_norm(features, dim=1, keepdim=True).clamp_min(1e-8)
        trace_tensor(trace, "feature_norm", norm)
        features = features / norm
        trace_tensor(trace, "normalized_features", features)
        mean = self.mean(features)
        trace_tensor(trace, "mean", mean)
        log_std = torch.clamp(self.log_std(features), min=-20.0, max=2.0)
        trace_tensor(trace, "clamped_log_variance", log_std)

        # Match the reference implementation's MultivariateNormal covariance.
        distribution = MultivariateNormal(mean, covariance_matrix=torch.diag_embed(log_std.exp()))
        trace_tensor(trace, "covariance", distribution.covariance_matrix)
        trace_tensor(trace, "scale_tril", distribution.scale_tril)
        if trace is not None and obs.device.type == "cpu":
            trace["sample_rng_state"] = torch.get_rng_state().clone()
            generator = torch.Generator(device="cpu")
            generator.set_state(trace["sample_rng_state"])
            trace["standard_normal"] = torch.empty_like(mean).normal_(generator=generator)
        pre_tanh_action = distribution.rsample()
        trace_tensor(trace, "pre_tanh_action", pre_tanh_action)
        if trace is not None:
            # Observational reconstruction; exact sampling replay uses saved RNG state.
            trace["reconstructed_standard_normal"] = torch.linalg.solve_triangular(
                distribution.scale_tril.detach(),
                (pre_tanh_action - mean).detach().unsqueeze(-1), upper=False,
            ).squeeze(-1).cpu().clone()
        log_prob = distribution.log_prob(pre_tanh_action)
        trace_tensor(trace, "gaussian_log_prob", log_prob)
        log_prob -= (
            2.0
            * (
                math.log(2.0)
                - pre_tanh_action
                - F.softplus(-2.0 * pre_tanh_action)
            )
        ).sum(dim=1)
        action = torch.tanh(pre_tanh_action)
        trace_tensor(trace, "action", action)
        trace_tensor(trace, "log_prob", log_prob)
        return action, log_prob


class Critic(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, hidden_units: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Linear(obs_dim + action_dim, hidden_units),
            nn.LeakyReLU(),
            nn.Linear(hidden_units, hidden_units),
            nn.LeakyReLU(),
        )
        self.value = nn.Linear(hidden_units, 1)
        self.apply(_orthogonal_init)

    def forward(self, obs: torch.Tensor, action: torch.Tensor, trace: dict[str, Any] | None = None) -> torch.Tensor:
        inputs = trace_tensor(trace, "inputs", torch.cat((obs, action), dim=1))
        features = inputs
        for index, layer in enumerate(self.features):
            features = trace_tensor(trace, f"features_{index}", layer(features))
        trace_tensor(trace, "features", features)
        norm = torch.linalg.vector_norm(features, dim=1, keepdim=True).clamp_min(1e-8)
        trace_tensor(trace, "feature_norm", norm)
        features = features / norm
        trace_tensor(trace, "normalized_features", features)
        value = self.value(features).view(-1)
        trace_tensor(trace, "value", value)
        return value


class AVG:
    """One-transition-at-a-time AVG agent; no replay, batches, or target critic."""

    def __init__(self, config: AVGConfig) -> None:
        self.config = config
        self.device = torch.device(config.device)
        self.actor = Actor(config.obs_dim, config.action_dim, config.hidden_units).to(self.device)
        self.critic = Critic(config.obs_dim, config.action_dim, config.hidden_units).to(
            self.device
        )
        betas = (config.beta1, config.beta2)
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(), lr=config.actor_lr, betas=betas
        )
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(), lr=config.critic_lr, betas=betas
        )
        self.td_scaler = TDErrorScaler()
        self.episode_return = 0.0

    def act(self, observation: np.ndarray, trace: dict[str, Any] | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        obs = torch.as_tensor(observation, dtype=torch.float32, device=self.device).view(1, -1)
        return self.actor(obs, trace=trace)

    def update(
        self,
        observation: np.ndarray,
        action: torch.Tensor,
        next_observation: np.ndarray,
        reward: float,
        terminated: bool,
        log_prob: torch.Tensor,
        trace: dict[str, Any] | None = None,
    ) -> None:
        obs = torch.as_tensor(observation, dtype=torch.float32, device=self.device).view(1, -1)
        next_obs = torch.as_tensor(
            next_observation, dtype=torch.float32, device=self.device
        ).view(1, -1)

        entropy_adjusted_reward = reward - self.config.alpha * float(log_prob.detach().item())
        self.episode_return += entropy_adjusted_reward
        if terminated:
            self.td_scaler.update(entropy_adjusted_reward, 0.0, self.episode_return)
            self.episode_return = 0.0
        else:
            self.td_scaler.update(entropy_adjusted_reward, self.config.gamma, None)

        def section(name: str) -> dict[str, Any] | None:
            if trace is None:
                return None
            trace[name] = {}
            return trace[name]

        current_q = self.critic(obs, action.detach(), trace=section("critic_current"))
        with torch.no_grad():
            next_action, next_log_prob = self.actor(next_obs, trace=section("actor_next"))
            next_q = self.critic(next_obs, next_action, trace=section("critic_next"))
            next_value = next_q - self.config.alpha * next_log_prob
        trace_tensor(trace, "next_value", next_value)

        td_error = (
            reward
            + (0.0 if terminated else self.config.gamma) * next_value
            - current_q
        )
        critic_loss = (td_error / self.td_scaler.sigma).square()
        trace_tensor(trace, "td_error", td_error)
        trace_tensor(trace, "critic_loss", critic_loss)
        if trace is not None:
            trace["td_sigma"] = self.td_scaler.sigma
            trace["entropy_adjusted_reward"] = entropy_adjusted_reward

        policy_loss = self.config.alpha * log_prob - self.critic(obs, action, trace=section("critic_policy"))
        trace_tensor(trace, "policy_loss", policy_loss)
        self.actor_optimizer.zero_grad()
        policy_loss.backward()
        if trace is not None:
            trace["actor_gradients"] = {name: p.grad.detach().cpu().clone() if p.grad is not None else None for name, p in self.actor.named_parameters()}
        self.actor_optimizer.step()

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        if trace is not None:
            trace["critic_gradients"] = {name: p.grad.detach().cpu().clone() if p.grad is not None else None for name, p in self.critic.named_parameters()}
        self.critic_optimizer.step()


def _make_env(env_id: str) -> tuple[Any, Any]:
    try:
        import gymnasium as gym
        from gymnasium.wrappers import ClipAction, FlattenObservation, NormalizeObservation
    except ImportError as error:
        raise RuntimeError(
            "AVG training requires Gymnasium and MuJoCo. Install the paper-era "
            "environment dependencies with `python -m pip install "
            "'gymnasium[mujoco]==0.29.1'`."
        ) from error

    base_env = gym.make(env_id)
    flattened_env = FlattenObservation(base_env)
    normalized_env = NormalizeObservation(flattened_env)
    return ClipAction(normalized_env), normalized_env


ROOT = Path(__file__).resolve().parents[1]


class DiagonalActor(Actor):
    """Analytic diagonal Gaussian; avoids generic covariance factorization.

    Same log-variance convention and reparameterized objective as Actor.
    Explicit noise is supported for independent native-distribution tests.
    """
    def forward(self, obs, trace=None, noise=None):
        if trace is not None:raise ValueError('Use original Actor for instrumentation')
        h=self.features(obs);h=h/torch.linalg.vector_norm(h,dim=1,keepdim=True).clamp_min(1e-8)
        mean=self.mean(h);lv=self.log_std(h).clamp(-20,2)
        eps=torch.randn_like(mean) if noise is None else noise
        z=mean+lv.exp().sqrt()*eps
        lp=(-.5*(eps.square()+lv+math.log(2*math.pi))).sum(dim=1)
        lp-=(2*(math.log(2)-z-F.softplus(-2*z))).sum(dim=1)
        return z.tanh(),lp

    def mean_action(self, obs):
        h=self.features(obs);h=h/torch.linalg.vector_norm(h,dim=1,keepdim=True).clamp_min(1e-8)
        return self.mean(h).tanh()


class TinyAVG(AVG):
    def __init__(self, config):
        self.config=config;self.device=torch.device('cpu')
        self.actor=DiagonalActor(config.obs_dim,config.action_dim,config.hidden_units)
        self.critic=Critic(config.obs_dim,config.action_dim,config.hidden_units)
        self.actor_optimizer=torch.optim.Adam(self.actor.parameters(),lr=config.actor_lr,betas=(0.,config.beta2))
        self.critic_optimizer=torch.optim.Adam(self.critic.parameters(),lr=config.critic_lr,betas=(0.,config.beta2))
        self.td_scaler=TDErrorScaler();self.episode_return=0.


def pendulum_observation(raw):
    result=np.asarray(raw,dtype=np.float32).copy();result[2]/=8.
    return result


def make_pendulum_env(task='swingup'):
    import gymnasium as gym
    class UprightBalance(gym.Wrapper):
        """Explicit smaller task: same pendulum physics, local resets/fall boundary."""
        def reset(self,**kwargs):
            return self.env.reset(**{**kwargs,'options':{'x_init':.1,'y_init':.1}})

        def step(self,action):
            obs,_,terminated,truncated,info=self.env.step(action)
            theta=math.atan2(float(obs[1]),float(obs[0]));velocity=float(obs[2])
            fallen=abs(theta)>.5
            reward=-5. if fallen else 1.-theta**2-.05*velocity**2-.001*float(action[0])**2
            return obs,reward,bool(terminated or fallen),truncated,info
    env=gym.make('Pendulum-v1')
    return UprightBalance(env) if task=='balance' else env


def evaluate_pendulum_legacy(actor, seeds, *, record=False,task='swingup'):
    env=make_pendulum_env(task);returns=[];lengths=[];trajectory=[]
    with torch.no_grad():
        for seed in seeds:
            raw,_=env.reset(seed=int(seed));total=0.
            for step in range(200):
                obs=pendulum_observation(raw)
                a=float(actor.mean_action(torch.tensor(obs).reshape(1,-1))[0,0])
                nxt,r,term,trunc,_=env.step(np.array([2*a],dtype=np.float32));total+=r
                if record:trajectory.append({'episode_seed':int(seed),'step':step,'observation':raw.tolist(),
                                              'action':a,'reward':float(r),'next_observation':nxt.tolist()})
                raw=nxt
                if term or trunc:break
            returns.append(total)
            lengths.append(step+1)
    env.close()
    return {'returns':returns,'lengths':lengths,'mean':float(np.mean(returns)),'std':float(np.std(returns)),
            **({'trajectory':trajectory} if record else {})}


def save_pendulum_legacy_checkpoint(path, agent, step, seed):
    torch.save({'schema':'avg-pendulum-demo-v1','config':asdict(agent.config),'step':step,'seed':seed,
                'actor':agent.actor.state_dict(),'critic':agent.critic.state_dict(),
                'actor_optimizer':agent.actor_optimizer.state_dict(),'critic_optimizer':agent.critic_optimizer.state_dict(),
                'td_scaler':{name:{'count':int(getattr(agent.td_scaler,name).count),
                                  'mean':float(getattr(agent.td_scaler,name).mean),
                                  'm2':float(getattr(agent.td_scaler,name).m2)}
                             for name in ('reward','discount','return_squared')},
                'episode_return':agent.episode_return,'torch_rng':torch.get_rng_state()},path)


def run_pendulum_legacy(output,*,seeds=(7,11,19),steps=20000,eval_every=5000,hidden=3,actor_lr=3e-4,critic_lr=.0021,
        alpha=.03,gamma=.99,reward_scale=.1,eval_seed_start=10000,task='swingup'):
    import gymnasium as gym
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=True)
    if (output/'protocol.json').exists():raise FileExistsError('Choose a fresh output directory')
    torch.set_num_threads(1)
    config=AVGConfig(obs_dim=3,action_dim=1,hidden_units=hidden,actor_lr=actor_lr,critic_lr=critic_lr,alpha=alpha,gamma=gamma)
    minimum_improvement=75. if task=='balance' else 200.
    seed_improvement=50. if task=='balance' else 200.
    minimum_return=150. if task=='balance' else -500.
    protocol={'schema':'avg-pendulum-learning-gate-v1','task':task,
              'environment':'standard Gymnasium Pendulum-v1' if task=='swingup' else 'Explicit UprightBalance wrapper on Pendulum-v1',
              'balance_definition':None if task=='swingup' else {'reset_angle_and_velocity':[-.1,.1],
                  'termination':'abs(theta) > .5 rad','reward':'-5 on fall; otherwise 1 - theta^2 - .05*velocity^2 - .001*torque^2',
                  'horizon':200,'physics':'Unmodified Gymnasium Pendulum-v1'},
              'gymnasium':gym.__version__,'torch':torch.__version__,'numpy':np.__version__,
              'config':asdict(config),'training_seeds':list(seeds),'steps_per_seed':steps,'evaluation_every':eval_every,
              'evaluation_seeds':list(range(eval_seed_start,eval_seed_start+10)),'evaluation':'200-step deterministic mean actions; no learning',
              'baseline':'Frozen initial actor on identical evaluation seeds',
              'observation':'[cos(theta), sin(theta), angular_velocity / 8] (fixed scaling)',
              'action':'2*tanh(sample), physical torque [-2,2]','training_reward_scale':reward_scale,
              'termination':'Only true termination suppresses bootstrap; time-limit truncation resets environment only',
              'optimizer':'Separate Adam, betas=(0,.999), one update per transition; no replay or target networks',
              'gate':{'minimum_seed_count':3,'minimum_fraction_improved':2/3,'per_seed_improvement':seed_improvement,
                      'minimum_mean_paired_improvement':minimum_improvement,'minimum_final_mean_return':minimum_return},
              'claim':'Demonstration threshold, not the Pendulum solved threshold or RTL evidence',
              'source_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in (Path(__file__).resolve(),)}}
    sources=output/'sources';sources.mkdir()
    for path in (Path(__file__).resolve(),):
        shutil.copyfile(path,sources/path.name)
    import inspect
    from gymnasium.envs.classic_control.pendulum import PendulumEnv
    shutil.copyfile(inspect.getfile(PendulumEnv),sources/'gymnasium_pendulum.py')
    protocol['archived_source_sha256']={str(p.relative_to(output)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources.iterdir()}
    (output/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    results=[];start=time.monotonic()
    for seed in seeds:
        torch.manual_seed(seed);np.random.seed(seed);agent=TinyAVG(config)
        directory=output/f'seed_{seed}';directory.mkdir()
        save_pendulum_legacy_checkpoint(directory/'initial.pt',agent,0,seed)
        initial=evaluate_pendulum_legacy(agent.actor,protocol['evaluation_seeds'],task=task)
        (directory/'baseline.json').write_text(json.dumps(initial,indent=2)+'\n')
        env=make_pendulum_env(task);raw,_=env.reset(seed=seed);obs=pendulum_observation(raw)
        history=[{'step':0,'evaluation':initial}];episode_return=0.;episode=0;updates=0
        print(json.dumps({'seed':seed,'step':0,'evaluation_mean':initial['mean']}),flush=True)
        with (directory/'training.csv').open('w') as f:
            writer=csv.DictWriter(f,fieldnames=['step','episode','reward','episode_return','truncated','terminated','sigma']);writer.writeheader()
            try:
                for step in range(1,steps+1):
                    action,lp=agent.act(obs);a=action.detach().numpy().reshape(-1)
                    nxt,r,term,trunc,_=env.step(2*a);nobs=pendulum_observation(nxt)
                    agent.update(obs,action,nobs,float(r)*reward_scale,term,lp);updates+=1
                    episode_return+=float(r)
                    writer.writerow({'step':step,'episode':episode,'reward':r,'episode_return':episode_return,
                                     'truncated':trunc,'terminated':term,'sigma':agent.td_scaler.sigma})
                    if step%1000==0:
                        for role in ('actor','critic'):
                            for p in getattr(agent,role).parameters():
                                if not torch.isfinite(p).all():raise FloatingPointError(f'Nonfinite {role} state')
                    if term or trunc:raw,_=env.reset();obs=pendulum_observation(raw);episode+=1;episode_return=0.
                    else:obs=nobs
                    if step%eval_every==0 or step==steps:
                        evaluation=evaluate_pendulum_legacy(agent.actor,protocol['evaluation_seeds'],task=task)
                        history.append({'step':step,'evaluation':evaluation})
                        save_pendulum_legacy_checkpoint(directory/f'step_{step}.pt',agent,step,seed)
                        (directory/'evaluations.json').write_text(json.dumps(history,indent=2)+'\n')
                        f.flush();print(json.dumps({'seed':seed,'step':step,'evaluation_mean':evaluation['mean'],
                                                   'elapsed_seconds':round(time.monotonic()-start,1)}),flush=True)
                final=history[-1]['evaluation'];results.append({'seed':seed,'updates':updates,'initial':initial,'final':final,
                                                               'improvement':final['mean']-initial['mean'],'history':history})
            finally:env.close()
    fraction=sum(r['improvement']>=seed_improvement for r in results)/len(results)
    improvement=float(np.mean([r['improvement'] for r in results]));mean=float(np.mean([r['final']['mean'] for r in results]))
    passed=len(results)>=3 and fraction>=2/3 and improvement>=minimum_improvement and mean>=minimum_return
    audit={'schema':'avg-pendulum-learning-result-v1','passed':passed,'seeds':results,
           'fraction_improved':fraction,'mean_paired_improvement':improvement,'mean_final_return':mean,
           'elapsed_seconds':time.monotonic()-start,'scope':'Float32 software behavioral gate; no RTL learning claim',
           'protocol_sha256':hashlib.sha256((output/'protocol.json').read_bytes()).hexdigest()}
    (output/'audit.json').write_text(json.dumps(audit,indent=2)+'\n');return audit


def pendulum_rms_state(wrapper):
    return {'mean':np.asarray(wrapper.obs_rms.mean).copy(),'var':np.asarray(wrapper.obs_rms.var).copy(),
            'count':float(wrapper.obs_rms.count),'epsilon':float(wrapper.epsilon)}


def normalize_pendulum(raw,stats):
    return np.asarray((np.asarray(raw)-stats['mean'])/np.sqrt(stats['var']+stats['epsilon']),dtype=np.float32)


def evaluate_pendulum(actor,stats,seeds,*,record=False,task="swingup"):
    env=make_pendulum_env(task);returns=[];lengths=[];terminations=[];trajectory=[]
    rng=torch.get_rng_state().clone()
    try:
        with torch.no_grad():
            for seed in seeds:
                raw,_=env.reset(seed=int(seed));total=0.
                for step in range(200):
                    obs=normalize_pendulum(raw,stats)
                    action=float(actor.mean_action(torch.as_tensor(obs).reshape(1,-1))[0,0])
                    nxt,reward,term,trunc,_=env.step(np.asarray([2*action],dtype=np.float32));total+=float(reward)
                    if record:trajectory.append({'episode_seed':int(seed),'step':step,'observation':raw.tolist(),
                        'action':action,'reward':float(reward),'next_observation':nxt.tolist()})
                    raw=nxt
                    if term or trunc:break
                returns.append(total);lengths.append(step+1);terminations.append(bool(term))
        if not torch.equal(rng,torch.get_rng_state()):raise AssertionError('Evaluation changed training RNG')
    finally:env.close()
    return {'mean':float(np.mean(returns)),'std':float(np.std(returns)),'returns':returns,'lengths':lengths,'terminations':terminations,
            **({'trajectory':trajectory} if record else {})}


def save_pendulum_checkpoint(path,agent,env,step,seed):
    torch.save({'schema':'avg-normalized-pendulum-checkpoint-v1','config':asdict(agent.config),'step':step,'seed':seed,
        'actor':agent.actor.state_dict(),'critic':agent.critic.state_dict(),
        'actor_optimizer':agent.actor_optimizer.state_dict(),'critic_optimizer':agent.critic_optimizer.state_dict(),
        'normalization':{k:torch.as_tensor(v) for k,v in pendulum_rms_state(env).items()},
        'td_scaler':{name:{'count':int(getattr(agent.td_scaler,name).count),'mean':float(getattr(agent.td_scaler,name).mean),
                          'm2':float(getattr(agent.td_scaler,name).m2)} for name in ('reward','discount','return_squared')},
        'episode_return':agent.episode_return,'torch_rng':torch.get_rng_state()},path)


def pendulum_seed_gate(history,fresh,task="swingup"):
    final_threshold=190. if task=="balance" else -250.
    retention_threshold=180. if task=="balance" else -300.
    last=history[-3:]
    return (len(last)==3 and all(r['step']>0 and r['evaluation']['mean']>=retention_threshold for r in last)
            and history[-1]['evaluation']['mean']>=final_threshold and fresh['mean']>=final_threshold)


def pendulum_deployment_gate(history,consecutive=3):
    """Predeclared acquisition rule: three full balancing evaluations in a row."""
    last=history[-consecutive:]
    return len(last)==consecutive and all(
        row['step']>0 and row['evaluation']['mean']>=180.
        and bool(row['evaluation']['lengths']) and all(n==200 for n in row['evaluation']['lengths'])
        and not any(row['evaluation'].get('terminations', []))
        for row in last)


def run_pendulum(output,*,seeds=(7,),steps=60000,eval_every=10000,hidden=256,actor_lr=.001,critic_lr=.003,alpha=.03,
        gamma=.99,eval_seed_start=10000,eval_episodes=10,fresh_seed_start=20000,fresh_episodes=50,task="swingup",
        lr_decay=1.,lr_decay_every=10000,stop_when_balanced=False):
    import gymnasium as gym
    from gymnasium.wrappers import NormalizeObservation
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=True)
    if (output/'protocol.json').exists():raise FileExistsError('Choose a fresh output directory')
    torch.set_num_threads(1)
    config=AVGConfig(obs_dim=3,action_dim=1,hidden_units=hidden,actor_lr=actor_lr,critic_lr=critic_lr,alpha=alpha,gamma=gamma)
    protocol={'schema':'avg-normalized-pendulum-v1','environment':'Unmodified Gymnasium Pendulum-v1' if task=='swingup' else 'Explicit UprightBalance on Pendulum-v1',
        'task':task,'config':asdict(config),
        'versions':{'gymnasium':gym.__version__,'numpy':np.__version__,'torch':torch.__version__},
        'training_seeds':list(seeds),'steps_per_seed':steps,'evaluation_every':eval_every,
        'deployment':{'stop_when_balanced':stop_when_balanced,'rule':'Stop at first three consecutive checkpoints with mean >=180 and every evaluation episode lasting 200 steps; freeze actor and observation statistics',
                      'fresh_gate':'Every fresh episode lasts 200 steps and mean >=180; all five training seeds must pass'},
        'learning_rate_schedule':{'factor':lr_decay,'every_steps':lr_decay_every,
            'rule':'Before update t, multiply initial actor and critic rates by factor ** ((t-1)//every_steps)'},
        'evaluation_seeds':list(range(eval_seed_start,eval_seed_start+eval_episodes)),
        'fresh_final_evaluation_seeds':list(range(fresh_seed_start,fresh_seed_start+fresh_episodes)),
        'observation':'Gymnasium NormalizeObservation, online running mean/variance; evaluation uses frozen copied statistics',
        'action':'2 * normalized tanh action; torque [-2,2]','reward':'Original raw Pendulum reward, no shaping or rescaling' if task=='swingup' else 'Original UprightBalance reward, no extra rescaling',
        'balance_definition':None if task=='swingup' else {'reset_angle_and_velocity':[-.1,.1],'fall_boundary':.5,'fall_reward':-5.,
            'upright_reward':'1 - theta^2 - .05*velocity^2 - .001*torque^2'},
        'termination':'200-step time limit retains bootstrap; balance additionally terminates on falling' if task=='balance' else 'Original 200-step time limit; truncation retains bootstrap',
        'update':'Original AVG.update, analytic actor verified against original native distribution; separate Adam betas (0,.999)',
        'gate':{'mode':'deployment' if stop_when_balanced else 'continued_learning_score',
                'minimum_seeds':5,'every_seed_final_mean_at_least':180. if stop_when_balanced else (190. if task=='balance' else -250.),
                'every_seed_fresh_final_mean_at_least':180. if stop_when_balanced else (190. if task=='balance' else -250.),
                'every_fresh_episode_must_last_200_steps':stop_when_balanced,
                'every_seed_last_three_checkpoint_means_at_least':180. if task=='balance' else -300.},
        'scope':'Software baseline; Pendulum-specific hyperparameters, not a published Pendulum reproduction or RTL result'}
    sources=output/'sources';sources.mkdir()
    for name in ('main_flow.py',):
        shutil.copyfile(ROOT/'scripts'/name,sources/name)
    import inspect
    from gymnasium.envs.classic_control.pendulum import PendulumEnv
    for cls,name in [(PendulumEnv,'gymnasium_pendulum.py'),(NormalizeObservation,'gymnasium_normalize_observation.py')]:
        shutil.copyfile(inspect.getfile(cls),sources/name)
    protocol['source_sha256']={str(p.relative_to(output)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources.iterdir()}
    (output/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    start=time.monotonic();results=[];failure=None
    try:
        for seed in seeds:
            torch.manual_seed(seed);agent=TinyAVG(config);env=NormalizeObservation(make_pendulum_env(task))
            directory=output/f'seed_{seed}';directory.mkdir()
            history=[];episode_return=0.;episodes=[];completed=0
            initial=evaluate_pendulum(agent.actor,pendulum_rms_state(env),protocol['evaluation_seeds'],task=task)
            history.append({'step':0,'evaluation':initial});save_pendulum_checkpoint(directory/'initial.pt',agent,env,0,seed)
            print(json.dumps({'seed':seed,'step':0,'mean':initial['mean']}),flush=True)
            obs,_=env.reset(seed=seed)
            try:
                with (directory/'episodes.jsonl').open('w') as log:
                    for step in range(1,steps+1):
                        factor=lr_decay**((step-1)//lr_decay_every)
                        agent.actor_optimizer.param_groups[0]['lr']=actor_lr*factor
                        agent.critic_optimizer.param_groups[0]['lr']=critic_lr*factor
                        action,lp=agent.act(obs)
                        nxt,reward,term,trunc,_=env.step(2*action.detach().numpy().reshape(-1))
                        agent.update(obs,action,nxt,float(reward),term,lp);completed=step;episode_return+=float(reward)
                        if term or trunc:
                            row={'step':step,'episode_return':episode_return,'terminated':bool(term),'truncated':bool(trunc)}
                            log.write(json.dumps(row)+'\n');episodes.append(row);episode_return=0.;obs,_=env.reset()
                        else:obs=nxt
                        if step%1000==0:
                            for role in ('actor','critic'):
                                for parameter in getattr(agent,role).parameters():
                                    if not torch.isfinite(parameter).all():raise FloatingPointError(f'Nonfinite {role} state at {step}')
                        if step%eval_every==0 or step==steps:
                            stats=pendulum_rms_state(env);evaluation=evaluate_pendulum(agent.actor,stats,protocol['evaluation_seeds'],task=task)
                            history.append({'step':step,'evaluation':evaluation})
                            save_pendulum_checkpoint(directory/f'step_{step}.pt',agent,env,step,seed)
                            (directory/'evaluations.json').write_text(json.dumps(history,indent=2)+'\n');log.flush()
                            print(json.dumps({'seed':seed,'step':step,'mean':evaluation['mean'],'elapsed_seconds':round(time.monotonic()-start,1)}),flush=True)
                            if stop_when_balanced and pendulum_deployment_gate(history):break
                final=evaluate_pendulum(agent.actor,pendulum_rms_state(env),protocol['fresh_final_evaluation_seeds'],record=True,task=task)
                (directory/'fresh_final.json').write_text(json.dumps(final)+'\n')
                baseline_actor=TinyAVG(config).actor
                baseline_actor.load_state_dict(torch.load(directory/'initial.pt',weights_only=True)['actor'])
                # Also test the frozen initial actor through the learned normalizer.
                frozen=evaluate_pendulum(baseline_actor,pendulum_rms_state(env),protocol['fresh_final_evaluation_seeds'],task=task)
                (directory/'frozen_initial_with_final_normalizer.json').write_text(json.dumps(frozen,indent=2)+'\n')
                passed=(pendulum_deployment_gate(history) and final['mean']>=180. and all(n==200 for n in final['lengths']) and not any(final['terminations'])) if stop_when_balanced else pendulum_seed_gate(history,final,task)
                results.append({'seed':seed,'steps':completed,'passed':passed,'initial':initial,
                    'final':history[-1]['evaluation'],'fresh_final':{k:v for k,v in final.items() if k!='trajectory'},
                    'frozen_initial_with_final_normalizer':frozen,'history':history})
            finally:env.close()
    except Exception as error:
        failure={'type':type(error).__name__,'message':str(error),'traceback':traceback.format_exc()}
    audit={'schema':'avg-normalized-pendulum-result-v1','passed':not failure and len(results)>=5 and all(r['passed'] for r in results),
        'integration_passed':failure is None,'failure':failure,'seeds':results,'elapsed_seconds':time.monotonic()-start,
        'mean_final_return':float(np.mean([r['final']['mean'] for r in results])) if results else None,
        'protocol_sha256':hashlib.sha256((output/'protocol.json').read_bytes()).hexdigest()}
    (output/'audit.json').write_text(json.dumps(audit,indent=2)+'\n');return audit


def avg_capture_freeze(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, np.ndarray):
        return torch.from_numpy(value.copy())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: avg_capture_freeze(item) for (key, item) in value.items()}
    if isinstance(value, (tuple, list)):
        return [avg_capture_freeze(item) for item in value]
    return copy.deepcopy(value)


def avg_capture_snapshot(agent: AVG) -> dict[str, Any]:
    return avg_capture_freeze({'actor': agent.actor.state_dict(), 'critic': agent.critic.state_dict(), 'actor_optimizer': agent.actor_optimizer.state_dict(), 'critic_optimizer': agent.critic_optimizer.state_dict(), 'parameter_gradients': {role: {name: parameter.grad for (name, parameter) in module.named_parameters()} for (role, module) in [('actor', agent.actor), ('critic', agent.critic)]}, 'td_scaler': {name: vars(getattr(agent.td_scaler, name)) for name in ('reward', 'discount', 'return_squared')}, 'episode_return': agent.episode_return})


def avg_capture_restore_scaler(scaler: Any, state: dict[str, Any]) -> None:
    """Preserve RunningStats' scalar promotion after its first update.

    With NumPy 1.x, division by the Python count promotes the initial float32
    scalars to float64. Casting populated state back to float32 loses history.
    Infer the runtime's promotion rule for serialized Python scalar values.
    """
    for (name, fields) in state.items():
        stats = getattr(scaler, name)
        stats.count = fields['count']
        scalar_type = np.asarray(np.float32(0.0) / 1).dtype.type if stats.count else np.float32
        stats.mean = scalar_type(fields['mean'])
        stats.m2 = scalar_type(fields['m2'])


def avg_capture_restore(config: dict[str, Any], state: dict[str, Any]) -> AVG:
    agent = AVG(AVGConfig(**config))
    for role in ('actor', 'critic'):
        module = getattr(agent, role)
        module.load_state_dict(state[role])
        getattr(agent, role + '_optimizer').load_state_dict(copy.deepcopy(state[role + '_optimizer']))
        for (name, parameter) in module.named_parameters():
            grad = state['parameter_gradients'][role][name]
            parameter.grad = None if grad is None else grad.clone()
    avg_capture_restore_scaler(agent.td_scaler, state['td_scaler'])
    agent.episode_return = state['episode_return']
    return agent


def avg_capture_compare(expected: Any, actual: Any, path: str='root') -> int:
    """Exact comparison, including dtype/shape and disconnected gradients."""
    if isinstance(expected, torch.Tensor):
        if not isinstance(actual, torch.Tensor) or expected.dtype != actual.dtype or expected.shape != actual.shape:
            raise AssertionError(f'Tensor type/shape mismatch at {path}')
        if not torch.equal(expected, actual):
            raise AssertionError(f'Tensor value mismatch at {path}')
        if expected.is_floating_point() and (not torch.isfinite(expected).all()):
            raise AssertionError(f'Nonfinite tensor at {path}')
        return expected.numel()
    if isinstance(expected, dict):
        if expected.keys() != actual.keys():
            raise AssertionError(f'Key mismatch at {path}')
        return sum((avg_capture_compare(item, actual[key], f'{path}.{key}') for (key, item) in expected.items()))
    if isinstance(expected, list):
        if len(expected) != len(actual):
            raise AssertionError(f'Length mismatch at {path}')
        return sum((avg_capture_compare(item, other, f'{path}[{index}]') for (index, (item, other)) in enumerate(zip(expected, actual))))
    if expected != actual:
        raise AssertionError(f'Value mismatch at {path}: {expected!r} != {actual!r}')
    return 1


def avg_capture_execute(fixture: dict[str, Any], traced: bool) -> dict[str, Any]:
    agent = avg_capture_restore(fixture['config'], fixture['before'])
    transition = fixture['transition']
    torch.set_rng_state(fixture['rng_before_action'])
    actor_trace = {} if traced else None
    (action, log_prob) = agent.act(transition['observation'].numpy(), trace=actor_trace)
    rng_after_action = torch.get_rng_state().clone()
    update_trace = {} if traced else None
    agent.update(transition['observation'].numpy(), action, transition['next_observation'].numpy(), transition['reward'], transition['terminated'], log_prob, trace=update_trace)
    result = avg_capture_freeze({'action': action, 'log_prob': log_prob, 'rng_after_action': rng_after_action, 'rng_after_update': torch.get_rng_state(), 'actor_trace': actor_trace, 'update_trace': update_trace, 'after': avg_capture_snapshot(agent)})
    avg_capture_add_deltas(result, fixture['before'])
    return result


def avg_capture_add_deltas(result: dict[str, Any], before: dict[str, Any]) -> None:
    for role in ('actor', 'critic'):
        result['parameter_deltas_' + role] = {name: result['after'][role][name] - weight for (name, weight) in before[role].items()}


def avg_capture_verify(fixture: dict[str, Any]) -> dict[str, Any]:
    if fixture['schema'] != 'avg-single-update-v1':
        raise ValueError('Unsupported capture schema')
    count = avg_capture_compare(fixture['result'], avg_capture_execute(fixture, traced=True))
    plain = avg_capture_execute(fixture, traced=False)
    expected = {key: value for (key, value) in fixture['result'].items() if key not in ('actor_trace', 'update_trace')}
    avg_capture_compare(expected, {key: plain[key] for key in expected})
    for trace in (fixture['result']['actor_trace'], fixture['result']['update_trace']['actor_next']):
        reconstructed = trace['mean']['value'] + torch.matmul(trace['scale_tril']['value'], trace['standard_normal'].unsqueeze(-1)).squeeze(-1)
        avg_capture_compare(trace['pre_tanh_action']['value'], reconstructed, 'sample_reconstruction')
    return {'exact_replay': True, 'tracing_preserves_update': True, 'exact_noise_reconstruction': True, 'compared_values': count}


def avg_capture_normalization_state(wrapper: Any) -> dict[str, Any]:
    return avg_capture_freeze({'mean': wrapper.obs_rms.mean, 'variance': wrapper.obs_rms.var, 'count': wrapper.obs_rms.count, 'epsilon': wrapper.epsilon})


def avg_capture_capture(seed: int, synthetic: bool, terminated: bool) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    env = None
    try:
        if synthetic:
            rng = np.random.default_rng(seed)
            observation = rng.normal(size=17).astype(np.float32)
            next_observation = rng.normal(size=17).astype(np.float32)
            (reward, action_dim) = (1.0, 6)
            context = {'source': 'synthetic Walker-shaped diagnostic', 'truncated': False}
        else:
            (env, normalized) = _make_env(PAPER_CONFIG['env'])
            (observation, _) = env.reset(seed=seed)
            action_dim = int(np.prod(env.action_space.shape))
            context = {'source': PAPER_CONFIG['env'], 'normalization_before_step': avg_capture_normalization_state(normalized)}
            context['raw_observation'] = avg_capture_freeze(env.unwrapped._get_obs())
            context['qpos_before'] = avg_capture_freeze(env.unwrapped.data.qpos)
            context['qvel_before'] = avg_capture_freeze(env.unwrapped.data.qvel)
            context['mujoco_version'] = importlib.metadata.version('mujoco')
        agent = AVG(AVGConfig(obs_dim=int(observation.size), action_dim=action_dim))
        before = avg_capture_snapshot(agent)
        rng_before_action = torch.get_rng_state().clone()
        actor_trace: dict[str, Any] = {}
        (action, log_prob) = agent.act(observation, trace=actor_trace)
        rng_after_action = torch.get_rng_state().clone()
        environment_action = action.detach().cpu().numpy().reshape(-1)
        if env is not None:
            (next_observation, reward, terminated, truncated, _) = env.step(environment_action)
            context.update({'truncated': bool(truncated), 'normalization_after_step': avg_capture_normalization_state(normalized)})
            context['raw_next_observation'] = avg_capture_freeze(env.unwrapped._get_obs())
            context['qpos_after'] = avg_capture_freeze(env.unwrapped.data.qpos)
            context['qvel_after'] = avg_capture_freeze(env.unwrapped.data.qvel)
            context['bounded_environment_action'] = avg_capture_freeze(np.clip(environment_action, env.action_space.low, env.action_space.high))
        update_trace: dict[str, Any] = {}
        agent.update(observation, action, next_observation, float(reward), bool(terminated), log_prob, trace=update_trace)
        source = Path(__file__).with_name('main_flow.py')
        fixture = avg_capture_freeze({'schema': 'avg-single-update-v1', 'seed': seed, 'purpose': 'First update from random initialization; diagnostic, not gait or PC/hardware evidence', 'config': asdict(agent.config), 'context': context, 'provenance': {'torch': str(torch.__version__), 'numpy': np.__version__, 'gymnasium': importlib.metadata.version('gymnasium'), 'avg_source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(), 'capture_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}, 'before': before, 'rng_before_action': rng_before_action, 'transition': {'observation': observation, 'next_observation': next_observation, 'reward': float(reward), 'terminated': bool(terminated), 'environment_action': environment_action}, 'result': {'action': action, 'log_prob': log_prob, 'rng_after_action': rng_after_action, 'rng_after_update': torch.get_rng_state(), 'actor_trace': actor_trace, 'update_trace': update_trace, 'after': avg_capture_snapshot(agent)}})
        avg_capture_add_deltas(fixture['result'], before)
        return fixture
    finally:
        if env is not None:
            env.close()


class avg_graph_UpdateGraph:
    """Topologically ordered operations, shared parameter sources, explicit stops."""

    def __init__(self, fixture: dict[str, Any]):
        self.fixture = fixture
        self.nodes: list[dict[str, Any]] = []
        self.values: dict[str, torch.Tensor] = {}
        self.checks: list[dict[str, Any]] = []
        self.scaler_state: dict[str, Any] = {}
        self.distributions: dict[int, MultivariateNormal] = {}

    def add(self, name: str, operation: str, inputs: list[str] | None=None, *, no_grad: bool=False, reference: str | None=None, **attributes: Any) -> str:
        if name in self.values:
            raise ValueError(f'Duplicate graph node: {name}')
        inputs = inputs or []
        args = [self.values[key] for key in inputs]
        with torch.set_grad_enabled(not no_grad):
            value = self.evaluate(operation, args, attributes)
        self.values[name] = value
        self.nodes.append({'id': name, 'operation': operation, 'inputs': inputs, 'attributes': attributes, 'no_grad': no_grad, 'shape': list(value.shape), 'dtype': str(value.dtype), 'requires_grad': value.requires_grad, 'reference': reference})
        if reference is not None:
            expected: Any = self.fixture
            for key in reference.split('/'):
                expected = expected[key]
            expected = torch.as_tensor(expected, dtype=value.dtype)
            torch.testing.assert_close(value.detach(), expected, rtol=1e-06, atol=1e-07)
            self.checks.append({'node': name, 'exact': torch.equal(value.detach(), expected), 'max_abs_error': float((value.detach() - expected).abs().max())})
        return name

    def evaluate(self, op: str, args: list[torch.Tensor], attr: dict[str, Any]) -> torch.Tensor:
        if op == 'parameter':
            return self.fixture['before'][attr['role']][attr['key']].clone().requires_grad_()
        if op == 'observation':
            return self.fixture['transition'][attr['key']].to(torch.float32).reshape(1, -1)
        if op == 'noise':
            trace = self.fixture['result']['actor_trace'] if attr['call'] == 'actor_current' else self.fixture['result']['update_trace']['actor_next']
            return trace['standard_normal'].clone()
        if op == 'affine':
            return F.linear(*args)
        if op == 'leaky_relu':
            return F.leaky_relu(args[0], negative_slope=attr['slope'])
        if op == 'l2_norm':
            return torch.linalg.vector_norm(args[0], dim=1, keepdim=True)
        if op == 'clamp_min':
            return args[0].clamp_min(attr['minimum'])
        if op == 'divide':
            return args[0] / args[1]
        if op == 'clamp':
            return args[0].clamp(attr['minimum'], attr['maximum'])
        if op == 'exp':
            return args[0].exp()
        if op == 'diag_embed':
            return torch.diag_embed(args[0])
        if op == 'distribution_scale_tril':
            distribution = MultivariateNormal(args[0], covariance_matrix=args[1])
            self.distributions[id(args[1])] = distribution
            return distribution.scale_tril
        if op == 'sample_affine':
            return args[0] + torch.matmul(args[1], args[2].unsqueeze(-1)).squeeze(-1)
        if op == 'gaussian_log_prob':
            return self.distributions[id(args[1])].log_prob(args[2])
        if op == 'tanh_correction':
            z = args[0]
            return (2.0 * (math.log(2.0) - z - F.softplus(-2.0 * z))).sum(dim=1)
        if op == 'subtract':
            return args[0] - args[1]
        if op == 'tanh':
            return args[0].tanh()
        if op == 'concat':
            return torch.cat(args, dim=1)
        if op == 'flatten':
            return args[0].view(-1)
        if op == 'stop_gradient':
            return args[0].detach()
        if op == 'entropy_value':
            return args[0] - self.fixture['config']['alpha'] * args[1]
        if op == 'td_error':
            transition = self.fixture['transition']
            discount = 0.0 if transition['terminated'] else self.fixture['config']['gamma']
            return transition['reward'] + discount * args[0] - args[1]
        if op == 'square':
            return args[0].square()
        if op == 'policy_loss':
            return self.fixture['config']['alpha'] * args[0] - args[1]
        if op == 'td_scale_update':
            scaler = TDErrorScaler()
            avg_capture_restore_scaler(scaler, self.fixture['before']['td_scaler'])
            transition = self.fixture['transition']
            config = self.fixture['config']
            adjusted = transition['reward'] - config['alpha'] * float(args[0].item())
            episode_return = self.fixture['before']['episode_return'] + adjusted
            scaler.update(adjusted, 0.0 if transition['terminated'] else config['gamma'], episode_return if transition['terminated'] else None)
            for name in ('reward', 'discount', 'return_squared'):
                fields = vars(getattr(scaler, name))
                self.scaler_state[name] = {key: value.item() if isinstance(value, np.generic) else value for (key, value) in fields.items()}
            avg_capture_compare(self.fixture['result']['after']['td_scaler'], self.scaler_state)
            avg_capture_compare(self.fixture['result']['after']['episode_return'], 0.0 if transition['terminated'] else episode_return)
            return torch.tensor(scaler.sigma, dtype=torch.float64)
        raise ValueError(f'Unsupported graph operation: {op}')

    def parameters(self, role: str) -> None:
        for key in self.fixture['before'][role]:
            self.add(f'{role}.{key}', 'parameter', role=role, key=key)

    def features(self, call: str, role: str, source: str, reference: str, no_grad: bool) -> str:
        value = source
        for index in (0, 2):
            value = self.add(f'{call}.features_{index}', 'affine', [value, f'{role}.features.{index}.weight', f'{role}.features.{index}.bias'], no_grad=no_grad, reference=f'{reference}/features_{index}/value')
            value = self.add(f'{call}.features_{index + 1}', 'leaky_relu', [value], slope=0.01, no_grad=no_grad, reference=f'{reference}/features_{index + 1}/value')
        norm = self.add(f'{call}.norm_raw', 'l2_norm', [value], no_grad=no_grad)
        norm = self.add(f'{call}.norm', 'clamp_min', [norm], minimum=1e-08, no_grad=no_grad, reference=f'{reference}/feature_norm/value')
        return self.add(f'{call}.normalized', 'divide', [value, norm], no_grad=no_grad, reference=f'{reference}/normalized_features/value')

    def actor(self, call: str, observation: str, no_grad: bool=False) -> tuple[str, str]:
        ref = 'result/actor_trace' if call == 'actor_current' else 'result/update_trace/actor_next'
        features = self.features(call, 'actor', observation, ref, no_grad)
        mean = self.add(f'{call}.mean', 'affine', [features, 'actor.mean.weight', 'actor.mean.bias'], no_grad=no_grad, reference=f'{ref}/mean/value')
        raw = self.add(f'{call}.log_variance_raw', 'affine', [features, 'actor.log_std.weight', 'actor.log_std.bias'], no_grad=no_grad)
        bounded = self.add(f'{call}.log_variance', 'clamp', [raw], minimum=-20.0, maximum=2.0, no_grad=no_grad, reference=f'{ref}/clamped_log_variance/value')
        variance = self.add(f'{call}.variance', 'exp', [bounded], no_grad=no_grad)
        covariance = self.add(f'{call}.covariance', 'diag_embed', [variance], no_grad=no_grad, reference=f'{ref}/covariance/value')
        scale = self.add(f'{call}.scale', 'distribution_scale_tril', [mean, covariance], no_grad=no_grad, reference=f'{ref}/scale_tril/value')
        noise = self.add(f'{call}.noise', 'noise', call=call, no_grad=True)
        z = self.add(f'{call}.pre_tanh', 'sample_affine', [mean, scale, noise], no_grad=no_grad, reference=f'{ref}/pre_tanh_action/value')
        gaussian = self.add(f'{call}.gaussian_log_prob', 'gaussian_log_prob', [mean, covariance, z], no_grad=no_grad, reference=f'{ref}/gaussian_log_prob/value')
        correction = self.add(f'{call}.correction', 'tanh_correction', [z], no_grad=no_grad)
        log_prob = self.add(f'{call}.log_prob', 'subtract', [gaussian, correction], no_grad=no_grad, reference=f'{ref}/log_prob/value')
        action = self.add(f'{call}.action', 'tanh', [z], no_grad=no_grad, reference=f'{ref}/action/value')
        return (action, log_prob)

    def critic(self, call: str, observation: str, action: str, no_grad: bool=False) -> str:
        ref = f'result/update_trace/{call}'
        inputs = self.add(f'{call}.inputs', 'concat', [observation, action], no_grad=no_grad, reference=f'{ref}/inputs/value')
        features = self.features(call, 'critic', inputs, ref, no_grad)
        value = self.add(f'{call}.output', 'affine', [features, 'critic.value.weight', 'critic.value.bias'], no_grad=no_grad)
        return self.add(f'{call}.value', 'flatten', [value], no_grad=no_grad, reference=f'{ref}/value/value')

    def build(self) -> None:
        self.parameters('actor')
        self.parameters('critic')
        obs = self.add('observation', 'observation', key='observation')
        next_obs = self.add('next_observation', 'observation', key='next_observation')
        (action, log_prob) = self.actor('actor_current', obs)
        detached_log_prob = self.add('scaler_log_prob', 'stop_gradient', [log_prob])
        sigma = self.add('td_sigma', 'td_scale_update', [detached_log_prob], no_grad=True, reference='result/update_trace/td_sigma')
        detached_action = self.add('critic_action', 'stop_gradient', [action])
        current_q = self.critic('critic_current', obs, detached_action)
        (next_action, next_log_prob) = self.actor('actor_next', next_obs, no_grad=True)
        next_q = self.critic('critic_next', next_obs, next_action, no_grad=True)
        target = self.add('next_value', 'entropy_value', [next_q, next_log_prob], no_grad=True, reference='result/update_trace/next_value/value')
        error = self.add('td_error', 'td_error', [target, current_q], reference='result/update_trace/td_error/value')
        scaled_error = self.add('scaled_error', 'divide', [error, sigma])
        self.add('critic_loss', 'square', [scaled_error], reference='result/update_trace/critic_loss/value')
        policy_q = self.critic('critic_policy', obs, action)
        self.add('policy_loss', 'policy_loss', [log_prob, policy_q], reference='result/update_trace/policy_loss/value')

    def audit_gradients(self) -> dict[str, Any]:
        report = {}
        for (role, loss) in [('actor', 'policy_loss'), ('critic', 'critic_loss')]:
            keys = list(self.fixture['before'][role])
            parameters = [self.values[f'{role}.{key}'] for key in keys]
            gradients = torch.autograd.grad(self.values[loss], parameters, retain_graph=True)
            checks = []
            for (key, gradient) in zip(keys, gradients):
                expected = self.fixture['result']['update_trace'][f'{role}_gradients'][key]
                torch.testing.assert_close(gradient, expected, rtol=1e-05, atol=1e-07)
                checks.append({'parameter': key, 'exact': torch.equal(gradient, expected), 'max_abs_error': float((gradient - expected).abs().max())})
            report[role] = checks
        return report


avg_pc_features_RELATIVE_L2_TOLERANCE = 1e-05


avg_pc_features_SCALED_MAX_TOLERANCE = 1e-05


avg_pc_features_ABSOLUTE_ZERO_TOLERANCE = 1e-06


def avg_pc_features_error_metrics(actual: torch.Tensor, expected: torch.Tensor) -> dict[str, Any]:
    difference = (actual.detach() - expected.detach()).double()
    expected = expected.detach().double()
    finite = bool(torch.isfinite(actual).all() and torch.isfinite(expected).all())
    l2 = float(torch.linalg.vector_norm(difference))
    norm = float(torch.linalg.vector_norm(expected))
    maximum = float(difference.abs().max())
    scaled_max = maximum / max(1.0, float(expected.abs().max()))
    relative = l2 / norm if norm else None
    passed = finite and scaled_max <= avg_pc_features_SCALED_MAX_TOLERANCE
    passed = passed and (relative <= avg_pc_features_RELATIVE_L2_TOLERANCE if norm else l2 <= avg_pc_features_ABSOLUTE_ZERO_TOLERANCE)
    return {'passed': passed, 'exact': bool(torch.equal(actual.detach(), expected.to(actual.dtype))), 'relative_l2_error': relative, 'absolute_l2_error': l2, 'max_abs_error': maximum, 'scaled_max_error': scaled_max}


class avg_pc_features_FixedPredictionFeatures:
    """Synchronous Jacobi relaxation of explicit prediction-error units.

    eps_i[t+1] = (1-eta)*eps_i[t] + eta*sum_j J_ji(mu).T*eps_j[t]
    eps_output = supplied dL/d(normalized_features), clamped each tick.

    eps uses the positive loss-gradient convention. The frozen forward mu and
    derivatives are retained separately from error state (avoids subtractive
    cancellation in eps = belief - mu). No dense Jacobian is constructed.
    """

    @torch.no_grad()
    def __init__(self, inputs: torch.Tensor, parameters: dict[str, torch.Tensor], boundary: torch.Tensor, *, slope: float=0.01, floor: float=1e-08):
        if floor <= 0 or not 0 <= slope <= 1:
            raise ValueError('Require floor > 0 and 0 <= slope <= 1')
        self.inputs = inputs.detach().clone().reshape(1, -1)
        self.parameters = {key: value.detach().clone() for (key, value) in parameters.items()}
        (self.slope, self.floor) = (slope, floor)
        p = self.parameters
        z1 = F.linear(self.inputs, p['features.0.weight'], p['features.0.bias'])
        h1 = F.leaky_relu(z1, slope)
        z2 = F.linear(h1, p['features.2.weight'], p['features.2.bias'])
        h2 = F.leaky_relu(z2, slope)
        norm = torch.linalg.vector_norm(h2, dim=1, keepdim=True)
        denominator = norm.clamp_min(floor)
        self.predictions = {'features_0': z1, 'features_1': h1, 'features_2': z2, 'features_3': h2, 'norm_raw': norm, 'feature_norm': denominator, 'normalized_features': h2 / denominator}
        if boundary.shape != h2.shape or boundary.dtype != h2.dtype:
            raise ValueError('Boundary must match normalized feature shape and dtype')
        if not all((torch.isfinite(value).all() for value in [self.inputs, boundary, *p.values(), *self.predictions.values()])):
            raise ValueError('Nonfinite feature inputs, parameters or boundary')
        self.boundary = boundary.detach().clone()
        self.errors = {key: torch.zeros_like(value) for (key, value) in self.predictions.items()}
        self.errors['normalized_features'] = self.boundary.clone()
        self.ticks = 0

    @torch.no_grad()
    def targets(self) -> dict[str, torch.Tensor]:
        """Every target reads the previous tick only; no reverse sweep."""
        (mu, error) = (self.predictions, self.errors)
        h = mu['features_3']
        (n, d) = (mu['norm_raw'], mu['feature_norm'])
        direction = h / torch.where(n > 0, n, torch.ones_like(n))
        direction = torch.where(n > 0, direction, torch.zeros_like(direction))
        return {'features_0': error['features_1'] * torch.where(mu['features_0'] > 0, torch.ones_like(mu['features_0']), torch.full_like(mu['features_0'], self.slope)), 'features_1': error['features_2'] @ self.parameters['features.2.weight'], 'features_2': error['features_3'] * torch.where(mu['features_2'] > 0, torch.ones_like(mu['features_2']), torch.full_like(mu['features_2'], self.slope)), 'features_3': error['normalized_features'] / d + error['norm_raw'] * direction, 'norm_raw': error['feature_norm'] * (n >= self.floor).to(n.dtype), 'feature_norm': -(error['normalized_features'] * h).sum(dim=1, keepdim=True) / d.square(), 'normalized_features': self.boundary}

    @torch.no_grad()
    def tick(self, eta: float=0.5) -> None:
        if not 0 < eta <= 1:
            raise ValueError('Require 0 < eta <= 1 for this relaxation experiment')
        targets = self.targets()
        self.errors = {key: (1.0 - eta) * self.errors[key] + eta * target if key != 'normalized_features' else self.boundary.clone() for (key, target) in targets.items()}
        self.ticks += 1
        if not all((torch.isfinite(value).all() for value in self.errors.values())):
            raise FloatingPointError('Nonfinite PC error state')

    @torch.no_grad()
    def gradients(self) -> dict[str, torch.Tensor]:
        result = {}
        for (index, error, inputs) in [(0, self.errors['features_0'], self.inputs), (2, self.errors['features_2'], self.predictions['features_1'])]:
            result[f'features.{index}.weight'] = torch.outer(error.flatten(), inputs.flatten())
            result[f'features.{index}.bias'] = error.flatten().clone()
        return result

    @torch.no_grad()
    def residual(self) -> float:
        return max((float((self.errors[key] - value).abs().max()) for (key, value) in self.targets().items()))


def avg_pc_features_fixture_case(fixture: dict[str, Any], case: str) -> tuple[avg_pc_features_FixedPredictionFeatures, dict[str, Any]]:
    if case == 'actor_current':
        (role, trace) = ('actor', fixture['result']['actor_trace'])
        inputs = fixture['transition']['observation'].float().reshape(1, -1)
    elif case in ('critic_current', 'critic_policy'):
        (role, trace) = ('critic', fixture['result']['update_trace'][case])
        inputs = trace['inputs']['value']
    else:
        raise ValueError(f'Unknown differentiable feature call: {case}')
    params = {key: value for (key, value) in fixture['before'][role].items() if key.startswith('features.')}
    pc = avg_pc_features_FixedPredictionFeatures(inputs, params, trace['normalized_features']['gradient'])
    return (pc, trace)


def avg_pc_features_checkpoint(pc: avg_pc_features_FixedPredictionFeatures, trace: dict[str, Any]) -> dict[str, Any]:
    comparisons = {key: avg_pc_features_error_metrics(pc.errors[key], trace[key]['gradient']) for key in ('features_0', 'features_1', 'features_2', 'features_3', 'feature_norm', 'normalized_features')}
    return {'tick': pc.ticks, 'passed': all((item['passed'] for item in comparisons.values())), 'error_signals': comparisons, 'fixed_point_residual_max_abs': pc.residual()}


def avg_pc_features_audit_case(fixture: dict[str, Any], case: str, eta: float, max_ticks: int) -> tuple[dict[str, Any], dict[str, Any]]:
    (pc, trace) = avg_pc_features_fixture_case(fixture, case)
    for key in ('features_0', 'features_1', 'features_2', 'features_3', 'feature_norm', 'normalized_features'):
        if not torch.equal(pc.predictions[key], trace[key]['value']):
            raise AssertionError(f'Forward mismatch in {case}.{key}')
    history = [avg_pc_features_checkpoint(pc, trace)]
    first_pass = 0 if history[0]['passed'] else None
    start = time.perf_counter()
    for _ in range(max_ticks):
        pc.tick(eta)
        current = avg_pc_features_checkpoint(pc, trace)
        if first_pass is None and current['passed']:
            first_pass = pc.ticks
        history.append(current)
    wall_time = time.perf_counter() - start
    parameter_checks = {}
    if case != 'critic_policy':
        role = 'actor' if case == 'actor_current' else 'critic'
        expected = fixture['result']['update_trace'][f'{role}_gradients']
        parameter_checks = {key: avg_pc_features_error_metrics(value, expected[key]) for (key, value) in pc.gradients().items()}
    passed = history[-1]['passed'] and all((check['passed'] for check in parameter_checks.values()))
    report = {'case': case, 'eta': eta, 'ticks': max_ticks, 'passed': passed, 'first_signal_parity_tick': first_pass, 'forward_exact': True, 'parameter_checks': parameter_checks, 'history': history, 'wall_seconds_including_diagnostics': wall_time, 'cost_model': {'affine_mac_terms_forward': sum((pc.parameters[f'features.{i}.weight'].numel() for i in (0, 2))), 'affine_mac_terms_per_relaxation_tick': pc.parameters['features.2.weight'].numel(), 'vector_sum_reductions_per_tick': 1, 'forward_l2_norm_reductions': 1, 'note': 'Logical arithmetic counts, excluding elementwise work and diagnostic comparisons; not RTL cycles or speedup.'}}
    tensors = {'predictions': pc.predictions, 'errors': pc.errors, 'parameter_gradients': pc.gradients(), 'boundary': pc.boundary}
    return (report, tensors)


def avg_pc_update_candidate_inputs(fixture: dict[str, Any]) -> dict[str, Any]:
    """Allowlist: no captured gradient, activation, loss, or after-update state."""
    return avg_capture_freeze({'config': fixture['config'], 'parameters': {role: fixture['before'][role] for role in ('actor', 'critic')}, 'td_scaler': fixture['before']['td_scaler'], 'episode_return': fixture['before']['episode_return'], 'transition': {key: fixture['transition'][key] for key in ('observation', 'next_observation', 'reward', 'terminated')}, 'noise': {'current': fixture['result']['actor_trace']['standard_normal'], 'next': fixture['result']['update_trace']['actor_next']['standard_normal']}})


class avg_pc_update_PCUpdate:
    """Frozen forward graph; synchronous, explicit-Jacobian-product error units."""

    @torch.no_grad()
    def __init__(self, inputs: dict[str, Any], *, phase: str='update'):
        self.inputs = avg_capture_freeze(inputs)
        if inputs['config']['device'] != 'cpu':
            raise ValueError('This audit is CPU-only')
        self.nodes: dict[str, dict[str, Any]] = {}
        self.values: dict[str, torch.Tensor] = {}
        self.errors: dict[str, torch.Tensor] = {}
        self.scaler_after: dict[str, Any] = {}
        self.ticks = 0
        self.phase = phase
        if phase == 'act':
            dtype = self.inputs['parameters']['actor']['features.0.weight'].dtype
            obs = self.add('observation', 'constant', value=self.inputs['observation'].to(dtype).reshape(1, -1), stop=True)
            self.actor('actor_current', obs, self.inputs['noise'], stop=True)
            self.losses = ()
        elif phase == 'update':
            self.build()
            self.losses = ('policy_loss', 'critic_loss')
        else:
            raise ValueError(f'Unknown graph phase {phase!r}')
        for name in self.losses:
            self.errors[name] = torch.ones_like(self.values[name])

    @torch.no_grad()
    def add(self, name: str, op: str, parents: list[str] | None=None, *, stop: bool=False, **attributes: Any) -> str:
        if name in self.nodes:
            raise ValueError(f'Duplicate node {name}')
        parents = parents or []
        node = {'op': op, 'parents': parents, 'stop': stop, **attributes}
        args = [self.values[parent] for parent in parents]
        value = self.forward(node, args)
        if not torch.isfinite(value).all():
            raise FloatingPointError(f'Nonfinite prediction: {name}')
        (self.nodes[name], self.values[name]) = (node, value)
        self.errors[name] = torch.zeros_like(value)
        return name

    def forward(self, node: dict[str, Any], args: list[torch.Tensor]) -> torch.Tensor:
        op = node['op']
        if op == 'constant':
            return node['value'].detach().clone()
        if op == 'affine':
            p = self.inputs['parameters'][node['role']]
            return F.linear(args[0], p[node['key'] + '.weight'], p[node['key'] + '.bias'])
        if op == 'leaky_relu':
            return F.leaky_relu(args[0], 0.01)
        if op == 'norm':
            return torch.linalg.vector_norm(args[0], dim=1, keepdim=True)
        if op == 'clamp_min':
            return args[0].clamp_min(1e-08)
        if op == 'divide':
            return args[0] / args[1]
        if op == 'clamp':
            return args[0].clamp(-20.0, 2.0)
        if op == 'exp':
            return args[0].exp()
        if op == 'diag_embed':
            return torch.diag_embed(args[0])
        if op == 'cholesky':
            return torch.linalg.cholesky(args[0])
        if op == 'sample':
            return args[0] + torch.matmul(args[1], args[2].unsqueeze(-1)).squeeze(-1)
        if op == 'tanh':
            return args[0].tanh()
        if op == 'solve_triangular':
            return torch.linalg.solve_triangular(args[0], args[1].unsqueeze(-1), upper=False).squeeze(-1)
        if op == 'sum_last':
            return args[0].sum(dim=-1)
        if op == 'scale':
            return node['coefficient'] * args[0]
        if op == 'add_constant':
            return node['constant'] + args[0]
        if op == 'log_diagonal':
            return args[0].diagonal(dim1=-2, dim2=-1).log()
        if op == 'correction':
            return (2.0 * (math.log(2.0) - args[1] - F.softplus(-2.0 * args[0]))).sum(dim=1)
        if op == 'subtract':
            return args[0] - args[1]
        if op == 'concat':
            return torch.cat(args, dim=1)
        if op == 'flatten':
            return args[0].view(-1)
        if op == 'entropy_value':
            return args[0] - self.inputs['config']['alpha'] * args[1]
        if op == 'td_error':
            (t, c) = (self.inputs['transition'], self.inputs['config'])
            return t['reward'] + (0.0 if t['terminated'] else c['gamma']) * args[0] - args[1]
        if op == 'square':
            return args[0].square()
        if op == 'policy_loss':
            return self.inputs['config']['alpha'] * args[0] - args[1]
        if op == 'td_scale':
            scaler = TDErrorScaler()
            avg_capture_restore_scaler(scaler, self.inputs['td_scaler'])
            (t, c) = (self.inputs['transition'], self.inputs['config'])
            adjusted = t['reward'] - c['alpha'] * float(args[0].item())
            episode_return = self.inputs['episode_return'] + adjusted
            scaler.update(adjusted, 0.0 if t['terminated'] else c['gamma'], episode_return if t['terminated'] else None)
            self.scaler_after = avg_capture_freeze({name: vars(getattr(scaler, name)) for name in ('reward', 'discount', 'return_squared')})
            self.episode_return_after = 0.0 if t['terminated'] else episode_return
            return torch.tensor(scaler.sigma, dtype=torch.float64)
        raise ValueError(f'Unsupported forward operation {op}')

    def features(self, call: str, role: str, source: str, stop: bool) -> str:
        value = source
        for index in (0, 2):
            value = self.add(f'{call}.features_{index}', 'affine', [value], stop=stop, role=role, key=f'features.{index}', trainable=not stop and call != 'critic_policy')
            value = self.add(f'{call}.features_{index + 1}', 'leaky_relu', [value], stop=stop)
        norm = self.add(f'{call}.norm_raw', 'norm', [value], stop=stop)
        denominator = self.add(f'{call}.feature_norm', 'clamp_min', [norm], stop=stop)
        return self.add(f'{call}.normalized_features', 'divide', [value, denominator], stop=stop)

    def actor(self, call: str, observation: str, noise: torch.Tensor, stop: bool=False) -> tuple[str, str]:
        features = self.features(call, 'actor', observation, stop)
        mean = self.add(f'{call}.mean', 'affine', [features], stop=stop, role='actor', key='mean', trainable=not stop)
        raw = self.add(f'{call}.raw_log_variance', 'affine', [features], stop=stop, role='actor', key='log_std', trainable=not stop)
        logvar = self.add(f'{call}.clamped_log_variance', 'clamp', [raw], stop=stop)
        variance = self.add(f'{call}.variance', 'exp', [logvar], stop=stop)
        covariance = self.add(f'{call}.covariance', 'diag_embed', [variance], stop=stop)
        scale = self.add(f'{call}.scale_tril', 'cholesky', [covariance], stop=stop)
        epsilon = self.add(f'{call}.noise', 'constant', value=noise, stop=True)
        z = self.add(f'{call}.pre_tanh_action', 'sample', [mean, scale, epsilon], stop=stop)
        delta = self.add(f'{call}.delta', 'subtract', [z, mean], stop=stop)
        whitened = self.add(f'{call}.whitened', 'solve_triangular', [scale, delta], stop=stop)
        squared = self.add(f'{call}.whitened_squared', 'square', [whitened], stop=stop)
        mahalanobis = self.add(f'{call}.mahalanobis', 'sum_last', [squared], stop=stop)
        shifted = self.add(f'{call}.gaussian_constant', 'add_constant', [mahalanobis], stop=stop, constant=self.inputs['config']['action_dim'] * math.log(2 * math.pi))
        scaled = self.add(f'{call}.gaussian_quadratic', 'scale', [shifted], stop=stop, coefficient=-0.5)
        diagonal_log = self.add(f'{call}.diagonal_log', 'log_diagonal', [scale], stop=stop)
        logdet = self.add(f'{call}.half_logdet', 'sum_last', [diagonal_log], stop=stop)
        gaussian = self.add(f'{call}.gaussian_log_prob', 'subtract', [scaled, logdet], stop=stop)
        correction = self.add(f'{call}.correction', 'correction', [z, z], stop=stop)
        logprob = self.add(f'{call}.log_prob', 'subtract', [gaussian, correction], stop=stop)
        action = self.add(f'{call}.action', 'tanh', [z], stop=stop)
        return (action, logprob)

    def critic(self, call: str, observation: str, action: str, stop: bool=False) -> str:
        inputs = self.add(f'{call}.inputs', 'concat', [observation, action], stop=stop)
        features = self.features(call, 'critic', inputs, stop)
        value = self.add(f'{call}.output', 'affine', [features], stop=stop, role='critic', key='value', trainable=call == 'critic_current')
        return self.add(f'{call}.value', 'flatten', [value], stop=stop)

    def build(self) -> None:
        t = self.inputs['transition']
        dtype = self.inputs['parameters']['actor']['features.0.weight'].dtype
        obs = self.add('observation', 'constant', value=t['observation'].to(dtype).reshape(1, -1), stop=True)
        next_obs = self.add('next_observation', 'constant', value=t['next_observation'].to(dtype).reshape(1, -1), stop=True)
        (action, logprob) = self.actor('actor_current', obs, self.inputs['noise']['current'])
        sigma = self.add('td_sigma', 'td_scale', [logprob], stop=True)
        detached = self.add('detached_action', 'constant', value=self.values[action], stop=True)
        current_q = self.critic('critic_current', obs, detached)
        (next_action, next_logprob) = self.actor('actor_next', next_obs, self.inputs['noise']['next'], stop=True)
        next_q = self.critic('critic_next', next_obs, next_action, stop=True)
        target = self.add('next_value', 'entropy_value', [next_q, next_logprob], stop=True)
        error = self.add('td_error', 'td_error', [target, current_q])
        scaled = self.add('scaled_error', 'divide', [error, sigma])
        self.add('critic_loss', 'square', [scaled])
        policy_q = self.critic('critic_policy', obs, action)
        self.add('policy_loss', 'policy_loss', [logprob, policy_q])

    def vjp(self, name: str) -> list[torch.Tensor]:
        """Local frozen derivatives applied to this node's previous error."""
        (node, error) = (self.nodes[name], self.errors[name])
        args = [self.values[key] for key in node['parents']]
        (output, op) = (self.values[name], node['op'])
        if op == 'affine':
            return [error @ self.inputs['parameters'][node['role']][node['key'] + '.weight']]
        if op == 'leaky_relu':
            return [error * torch.where(args[0] > 0, torch.ones_like(args[0]), torch.full_like(args[0], 0.01))]
        if op == 'norm':
            denominator = torch.where(output > 0, output, torch.ones_like(output))
            return [error * torch.where(output > 0, args[0] / denominator, torch.zeros_like(args[0]))]
        if op == 'clamp_min':
            return [error * (args[0] >= 1e-08).to(args[0].dtype)]
        if op == 'divide':
            return [error / args[1], (-error * (args[0] / args[1] / args[1])).sum_to_size(args[1].shape)]
        if op == 'clamp':
            return [error * ((args[0] >= -20) & (args[0] <= 2)).to(args[0].dtype)]
        if op == 'exp':
            return [error * output]
        if op == 'diag_embed':
            return [error.diagonal(dim1=-2, dim2=-1)]
        if op == 'cholesky':
            adjoint = (output.mT @ error).tril()
            adjoint = 0.5 * (adjoint + adjoint.tril(-1).mT)
            adjoint = torch.linalg.solve_triangular(output.mT, adjoint, upper=True)
            return [torch.linalg.solve_triangular(output, adjoint, upper=False, left=False)]
        if op == 'sample':
            return [error, error.unsqueeze(-1) @ args[2].unsqueeze(-2), (args[1].mT @ error.unsqueeze(-1)).squeeze(-1)]
        if op == 'tanh':
            return [torch.ops.aten.tanh_backward(error, output)]
        if op == 'solve_triangular':
            delta_error = torch.linalg.solve_triangular(args[0].mT, error.unsqueeze(-1), upper=True)
            scale_error = -(delta_error @ output.unsqueeze(-2)).tril()
            return [scale_error, delta_error.squeeze(-1)]
        if op == 'sum_last':
            return [error.unsqueeze(-1).expand_as(args[0])]
        if op == 'scale':
            return [error * node['coefficient']]
        if op == 'add_constant':
            return [error]
        if op == 'log_diagonal':
            return [torch.diag_embed(error / args[0].diagonal(dim1=-2, dim2=-1))]
        if op == 'correction':
            upstream = error.unsqueeze(-1) * 2
            argument = -2 * args[0]
            softplus_error = torch.ops.aten.softplus_backward(-upstream, argument, 1, 20)
            return [-2 * softplus_error, -upstream]
        if op == 'subtract':
            return [error, -error]
        if op == 'concat':
            return list(error.split([arg.shape[1] for arg in args], dim=1))
        if op == 'flatten':
            return [error.reshape_as(args[0])]
        if op == 'td_error':
            (t, c) = (self.inputs['transition'], self.inputs['config'])
            return [error * (0.0 if t['terminated'] else c['gamma']), -error]
        if op == 'square':
            return [error * (2 * args[0])]
        if op == 'policy_loss':
            return [self.inputs['config']['alpha'] * error, -error]
        raise ValueError(f'Unsupported differentiable operation {op}')

    @torch.no_grad()
    def targets(self) -> dict[str, torch.Tensor]:
        targets = {name: torch.zeros_like(value) for (name, value) in self.values.items()}
        for (name, node) in reversed(list(self.nodes.items())):
            if node['stop']:
                continue
            for (parent, contribution) in zip(node['parents'], self.vjp(name)):
                if not self.nodes[parent]['stop']:
                    targets[parent].add_(contribution)
        for name in self.losses:
            targets[name] = torch.ones_like(targets[name])
        return targets

    @torch.no_grad()
    def tick(self, eta: float=0.5) -> None:
        if self.phase != 'update':
            raise ValueError('Action-only graphs have no learning error boundary')
        if not 0 < eta <= 1:
            raise ValueError('Require 0 < eta <= 1')
        targets = self.targets()
        self.errors = {name: targets[name] if name in self.losses else (1 - eta) * self.errors[name] + eta * targets[name] for name in self.nodes}
        self.ticks += 1
        if not all((torch.isfinite(error).all() for error in self.errors.values())):
            raise FloatingPointError('Nonfinite error unit')

    @torch.no_grad()
    def gradients(self) -> dict[str, dict[str, torch.Tensor]]:
        gradients = {role: {key: torch.zeros_like(value) for (key, value) in params.items()} for (role, params) in self.inputs['parameters'].items()}
        for (name, node) in self.nodes.items():
            if node['op'] != 'affine' or not node['trainable']:
                continue
            (role, key) = (node['role'], node['key'])
            (error, activity) = (self.errors[name].flatten(), self.values[node['parents'][0]].flatten())
            gradients[role][key + '.weight'].add_(torch.outer(error, activity))
            gradients[role][key + '.bias'].add_(error)
        return gradients


def avg_pc_update_check_forward(pc: avg_pc_update_PCUpdate, fixture: dict[str, Any]) -> dict[str, Any]:
    checks = {}
    for call in ('actor_current', 'actor_next', 'critic_current', 'critic_next', 'critic_policy'):
        trace = fixture['result']['actor_trace'] if call == 'actor_current' else fixture['result']['update_trace'][call]
        for (key, field) in trace.items():
            name = f'{call}.{key}'
            if name in pc.values and isinstance(field, dict) and ('value' in field):
                checks[name] = avg_pc_features_error_metrics(pc.values[name], field['value'])
    for name in ('next_value', 'td_error', 'critic_loss', 'policy_loss'):
        checks[name] = avg_pc_features_error_metrics(pc.values[name], fixture['result']['update_trace'][name]['value'])
    checks['td_sigma'] = avg_pc_features_error_metrics(pc.values['td_sigma'], torch.tensor(fixture['result']['update_trace']['td_sigma'], dtype=torch.float64))
    if pc.scaler_after != fixture['result']['after']['td_scaler'] or pc.episode_return_after != fixture['result']['after']['episode_return']:
        raise AssertionError('Scalar state mismatch')
    return checks


def avg_pc_update_check_gradients(pc: avg_pc_update_PCUpdate, fixture: dict[str, Any]) -> dict[str, Any]:
    checks = {}
    for (role, params) in pc.gradients().items():
        expected = fixture['result']['update_trace'][f'{role}_gradients']
        if params.keys() != expected.keys():
            raise AssertionError(f'Gradient parameter-set mismatch: {role}')
        for (key, value) in params.items():
            if value.shape != expected[key].shape or value.dtype != expected[key].dtype:
                raise AssertionError(f'Gradient shape/dtype mismatch: {role}.{key}')
            checks[f'{role}.{key}'] = avg_pc_features_error_metrics(value, expected[key])
    return checks


def avg_pc_update_audit(fixture: dict[str, Any], eta: float, ticks: int) -> tuple[dict[str, Any], dict[str, Any]]:
    if ticks < 0 or not 0 < eta <= 1:
        raise ValueError('Require ticks >= 0 and 0 < eta <= 1')
    pc = avg_pc_update_PCUpdate(avg_pc_update_candidate_inputs(fixture))
    forward = avg_pc_update_check_forward(pc, fixture)
    (history, first_pass) = ([], None)
    for tick in range(ticks + 1):
        if tick:
            pc.tick(eta)
        gradients = avg_pc_update_check_gradients(pc, fixture)
        passed = all((check['passed'] for check in gradients.values()))
        if passed and first_pass is None:
            first_pass = tick
        history.append({'tick': tick, 'passed': passed, 'max_relative_l2_error': max((item['relative_l2_error'] or 0 for item in gradients.values())), 'max_scaled_error': max((item['scaled_max_error'] for item in gradients.values()))})
    targets = pc.targets()
    return ({'eta': eta, 'ticks': ticks, 'passed': history[-1]['passed'] and all((c['passed'] for c in forward.values())), 'first_gradient_parity_tick': first_pass, 'forward_checks': forward, 'gradient_checks': gradients, 'history': history, 'nodes': len(pc.nodes), 'graph': [{'id': name, **{key: value for (key, value) in node.items() if key != 'value'}, 'shape': list(pc.values[name].shape), 'dtype': str(pc.values[name].dtype)} for (name, node) in pc.nodes.items()], 'fixed_point_residual_max_abs': max((float((pc.errors[k] - targets[k]).abs().max()) for k in targets))}, {'predictions': pc.values, 'errors': pc.errors, 'gradients': pc.gradients(), 'td_scaler_after': pc.scaler_after, 'episode_return_after': pc.episode_return_after})


avg_pc_stream_PROTOCOL = {'rtol': 1e-05, 'weights_atol': 1e-06, 'gradients_atol': 1e-06, 'outputs_atol': 1e-06, 'scalar_state_atol': 1e-06, 'adam_exp_avg_atol': 1e-06, 'adam_exp_avg_sq_atol': 1e-10, 'integer_counts_and_optimizer_steps': 'exact', 'eta': 1.0, 'pc_ticks': 32, 'comparison': 'Per-element abs(candidate-reference) <= atol + rtol*abs(reference); all finite'}


class avg_pc_stream_PCStreamLearner:
    """Persistent own weights/Adam/scaler; no reference agent or gradients input."""

    def __init__(self, config: dict[str, Any], initial: dict[str, Any]):
        self.agent = avg_capture_restore(config, initial)
        self.config = copy.deepcopy(config)

    def step(self, transition: dict[str, Any], noise: dict[str, torch.Tensor]) -> tuple[avg_pc_update_PCUpdate, dict[str, Any]]:
        before = avg_capture_snapshot(self.agent)
        inputs = {'config': self.config, 'parameters': {role: before[role] for role in ('actor', 'critic')}, 'td_scaler': before['td_scaler'], 'episode_return': before['episode_return'], 'transition': transition, 'noise': noise}
        pc = avg_pc_update_PCUpdate(inputs)
        for _ in range(avg_pc_stream_PROTOCOL['pc_ticks']):
            pc.tick(avg_pc_stream_PROTOCOL['eta'])
        gradients = pc.gradients()
        for role in ('actor', 'critic'):
            optimizer = getattr(self.agent, role + '_optimizer')
            optimizer.zero_grad(set_to_none=True)
            for (name, parameter) in getattr(self.agent, role).named_parameters():
                parameter.grad = gradients[role][name].detach().clone()
            optimizer.step()
        avg_capture_restore_scaler(self.agent.td_scaler, pc.scaler_after)
        self.agent.episode_return = pc.episode_return_after
        return (pc, before)


def avg_pc_stream_tensor_check(name: str, reference: Any, candidate: Any, atol: float, *, exact: bool=False) -> dict[str, Any]:

    def as_tensor(value: Any) -> torch.Tensor:
        return torch.as_tensor(value, dtype=torch.float64) if isinstance(value, (float, np.floating)) else torch.as_tensor(value)
    (ref, cand) = (as_tensor(reference), as_tensor(candidate))
    if ref.shape != cand.shape or ref.dtype != cand.dtype:
        return {'name': name, 'passed': False, 'reason': 'shape/dtype mismatch'}
    (ref, cand) = (ref.double(), cand.double())
    difference = (cand - ref).abs()
    finite = bool(torch.isfinite(ref).all() and torch.isfinite(cand).all())
    if not finite:
        return {'name': name, 'passed': False, 'reason': 'nonfinite value'}
    allowance = torch.zeros_like(ref) if exact else atol + avg_pc_stream_PROTOCOL['rtol'] * ref.abs()
    passed = finite and bool((difference <= allowance).all())
    ratio = difference / allowance.clamp_min(torch.finfo(torch.float64).tiny)
    return {'name': name, 'passed': passed, 'max_abs_error': float(difference.max()), 'max_tolerance_ratio': float(ratio.max()) if not exact else 0.0 if passed else None, 'relative_l2_error': float(torch.linalg.vector_norm(difference) / torch.linalg.vector_norm(ref).clamp_min(1e-30))}


def avg_pc_stream_compare_step(reference: AVG, candidate: avg_pc_stream_PCStreamLearner, pc: avg_pc_update_PCUpdate, action: torch.Tensor, log_prob: torch.Tensor, trace: dict[str, Any]) -> dict[str, Any]:
    checks: dict[str, list[dict[str, Any]]] = {name: [] for name in ('weights', 'gradients', 'optimizer', 'outputs', 'scalar_state')}
    for role in ('actor', 'critic'):
        ref_params = dict(getattr(reference, role).named_parameters())
        cand_params = dict(getattr(candidate.agent, role).named_parameters())
        if ref_params.keys() != cand_params.keys():
            raise AssertionError('Parameter-set mismatch')
        for key in ref_params:
            checks['weights'].append(avg_pc_stream_tensor_check(f'{role}.{key}', ref_params[key].detach(), cand_params[key].detach(), avg_pc_stream_PROTOCOL['weights_atol']))
            checks['gradients'].append(avg_pc_stream_tensor_check(f'{role}.{key}', trace[role + '_gradients'][key], cand_params[key].grad, avg_pc_stream_PROTOCOL['gradients_atol']))
        ref_optimizer = getattr(reference, role + '_optimizer').state_dict()
        cand_optimizer = getattr(candidate.agent, role + '_optimizer').state_dict()
        if avg_capture_freeze(ref_optimizer['param_groups']) != avg_capture_freeze(cand_optimizer['param_groups']) or ref_optimizer['state'].keys() != cand_optimizer['state'].keys():
            raise AssertionError('Optimizer configuration/state-set mismatch')
        for (key, state) in ref_optimizer['state'].items():
            for (field, value) in state.items():
                checks['optimizer'].append(avg_pc_stream_tensor_check(f'{role}.{key}.{field}', value, cand_optimizer['state'][key][field], avg_pc_stream_PROTOCOL.get('adam_' + field + '_atol', 0.0), exact=field == 'step'))
    ref_outputs = {'actor_current.action': action.detach(), 'actor_current.log_prob': log_prob.detach()}
    ref_outputs.update({name: trace[name]['value'] for name in ('next_value', 'td_error', 'policy_loss', 'critic_loss')})
    ref_outputs.update({f'actor_next.{key}': trace['actor_next'][key]['value'] for key in ('action', 'log_prob')})
    ref_outputs.update({f'{call}.value': trace[call]['value']['value'] for call in ('critic_current', 'critic_next', 'critic_policy')})
    ref_outputs['td_sigma'] = torch.tensor(trace['td_sigma'], dtype=torch.float64)
    for (name, value) in ref_outputs.items():
        checks['outputs'].append(avg_pc_stream_tensor_check(name, value, pc.values[name], avg_pc_stream_PROTOCOL['outputs_atol']))
    for name in ('reward', 'discount', 'return_squared'):
        for (field, value) in vars(getattr(reference.td_scaler, name)).items():
            other = getattr(getattr(candidate.agent.td_scaler, name), field)
            checks['scalar_state'].append(avg_pc_stream_tensor_check(f'{name}.{field}', value, other, avg_pc_stream_PROTOCOL['scalar_state_atol'], exact=field == 'count'))
    checks['scalar_state'].append(avg_pc_stream_tensor_check('episode_return', reference.episode_return, candidate.agent.episode_return, avg_pc_stream_PROTOCOL['scalar_state_atol']))
    return checks


def avg_pc_stream_summarize(checks: dict[str, list[dict[str, Any]]], step: int) -> dict[str, Any]:
    groups = {}
    for (category, items) in checks.items():
        numeric = [item for item in items if item.get('max_tolerance_ratio') is not None]
        worst = max(numeric, key=lambda item: item['max_tolerance_ratio']) if numeric else None
        groups[category] = {'passed': all((item['passed'] for item in items)), 'tensors_checked': len(items), 'failures': sum((not item['passed'] for item in items)), 'max_abs_error': max((item.get('max_abs_error', 0.0) for item in items), default=0.0), 'worst': worst}
    return {'step': step, 'passed': all((group['passed'] for group in groups.values())), 'categories': groups}


def avg_pc_stream_run_stream(output: Path, *, seed: int=7, stages: tuple[int, ...]=(100, 1000), synthetic: bool=False, hidden_units: int=256, replay: dict[str, Any] | None=None) -> dict[str, Any]:
    if not stages or list(stages) != sorted(set(stages)) or stages[0] <= 0:
        raise ValueError('Stages must be strictly increasing positive counts')
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'audit.json').exists():
        raise FileExistsError(f'Preserving completed audit in {output}; choose a new --output directory')
    (output / 'protocol.json').write_text(json.dumps(avg_pc_stream_PROTOCOL, indent=2) + '\n')
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    (env, wrapper) = (None, None)
    if replay is not None:
        if replay['schema'] != 'avg-controlled-stream-v1':
            raise ValueError('Unsupported stream schema')
        (config, initial) = (replay['config'], replay['initial'])
        reference = avg_capture_restore(config, initial)
        stages = tuple((stage for stage in stages if stage <= len(replay['records'])))
        if not stages:
            raise ValueError('Replay contains fewer records than requested first stage')
        stream = {'schema': 'avg-controlled-stream-v1', 'config': config, 'initial': initial, 'source': replay['source'], 'seed': replay['seed'], 'records': []}
    else:
        if synthetic:
            config = asdict(AVGConfig(obs_dim=17, action_dim=6, hidden_units=hidden_units))
            observation = np.random.default_rng(seed).normal(size=17).astype(np.float32)
        else:
            (env, wrapper) = _make_env(PAPER_CONFIG['env'])
            (observation, _) = env.reset(seed=seed)
            config = asdict(AVGConfig(obs_dim=observation.size, action_dim=env.action_space.shape[0], hidden_units=hidden_units))
        reference = AVG(AVGConfig(**config))
        initial = avg_capture_snapshot(reference)
        stream = {'schema': 'avg-controlled-stream-v1', 'config': config, 'initial': initial, 'source': 'synthetic diagnostic' if synthetic else PAPER_CONFIG['env'], 'seed': seed, 'records': []}
    rng = torch.get_rng_state().clone()
    candidate = avg_pc_stream_PCStreamLearner(config, initial)
    torch.set_rng_state(rng)
    (rows, stage_results, first_failure) = ([], [], None)
    synthetic_rng = np.random.default_rng(seed + 1)
    episodes = 0
    started = time.monotonic()
    try:
        for step in range(1, stages[-1] + 1):
            if replay is not None:
                record = replay['records'][step - 1]
                transition = record['transition']
                torch.set_rng_state(record['rng_before_action'])
                observation = transition['observation'].numpy()
            else:
                record = {'rng_before_action': torch.get_rng_state().clone()}
            actor_trace: dict[str, Any] = {}
            ref_before = avg_capture_snapshot(reference)
            (action, log_prob) = reference.act(observation, trace=actor_trace)
            if replay is None:
                if env is None:
                    next_observation = synthetic_rng.normal(size=17).astype(np.float32)
                    reward = float(synthetic_rng.normal())
                    (terminated, truncated) = (step % 7 == 0, step % 11 == 0)
                else:
                    (next_observation, reward, terminated, truncated, _) = env.step(action.detach().numpy().reshape(-1))
                transition = avg_capture_freeze({'observation': observation, 'next_observation': next_observation, 'reward': float(reward), 'terminated': bool(terminated)})
                record.update({'transition': transition, 'truncated': bool(truncated), 'environment_action': action.detach().clone()})
            else:
                next_observation = transition['next_observation'].numpy()
                (reward, terminated, truncated) = (transition['reward'], transition['terminated'], record['truncated'])
            trace: dict[str, Any] = {}
            reference.update(observation, action, next_observation, reward, terminated, log_prob, trace=trace)
            noise = {'current': actor_trace['standard_normal'], 'next': trace['actor_next']['standard_normal']}
            if replay is not None:
                for key in noise:
                    if not torch.equal(noise[key], record['noise'][key]):
                        raise AssertionError(f'Replay noise mismatch at step {step}')
            else:
                record['noise'] = avg_capture_freeze(noise)
            (pc, cand_before) = candidate.step(transition, record['noise'])
            checks = avg_pc_stream_compare_step(reference, candidate, pc, action, log_prob, trace)
            row = avg_pc_stream_summarize(checks, step)
            rows.append(row)
            stream['records'].append(avg_capture_freeze(record))
            if not row['passed'] and first_failure is None:
                first_failure = {'step': step, 'failed_checks': {category: [item for item in items if not item['passed']] for (category, items) in checks.items() if any((not item['passed'] for item in items))}}
                torch.save({'reference_before': ref_before, 'candidate_before': cand_before, 'reference_after': avg_capture_snapshot(reference), 'candidate_after': avg_capture_snapshot(candidate.agent), 'record': avg_capture_freeze(record), 'pc_predictions': pc.values, 'pc_gradients': pc.gradients()}, output / 'first_divergence.pt')
            if terminated or truncated:
                episodes += 1
                if replay is None and env is not None:
                    (observation, _) = env.reset()
                else:
                    observation = next_observation
            else:
                observation = next_observation
            if step % 25 == 0 or step in stages:
                print(f"step={step} first_divergence={(None if first_failure is None else first_failure['step'])} elapsed={time.monotonic() - started:.1f}s", flush=True)
            if step in stages:
                passed = first_failure is None
                stage_results.append({'steps': step, 'passed': passed})
                if not passed:
                    break
    finally:
        if env is not None:
            stream['normalization_final'] = avg_capture_freeze({'mean': wrapper.obs_rms.mean, 'variance': wrapper.obs_rms.var, 'count': wrapper.obs_rms.count})
            env.close()
    torch.save(stream, output / 'stream.pt')
    torch.save({'reference': avg_capture_snapshot(reference), 'candidate': avg_capture_snapshot(candidate.agent)}, output / 'final_states.pt')
    report = {'schema': 'avg-pc-stream-audit-v1', 'passed': first_failure is None, 'protocol': avg_pc_stream_PROTOCOL, 'source': stream['source'], 'seed': stream['seed'], 'config': config, 'steps_completed': len(rows), 'episodes_ended': episodes, 'stages': stage_results, 'first_divergence': first_failure, 'history': rows, 'wall_seconds': time.monotonic() - started, 'versions': {'torch': str(torch.__version__), 'numpy': np.__version__}, 'sources_sha256': {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in ('main_flow.py', 'main_flow.py', 'main_flow.py', 'main_flow.py')}, 'artifacts_sha256': {name: hashlib.sha256((output / name).read_bytes()).hexdigest() for name in ('stream.pt', 'final_states.pt', 'protocol.json')}, 'limitations': ['Reference-driven shared stream; candidate actions do not drive the environment.', 'Each learner generates its own current/next actions using common noise; observed transition/reward comes from reference action.', 'Episode resets are logged; no continuous embodied recovery or PC gait result is claimed.', 'Independent copies of reference PyTorch Adam; no optimizer hardware or fixed-point implementation.', 'Fixed-prediction PC gradient computation; no physical locality, RTL parity or speedup claim.']}
    if first_failure is not None:
        report['artifacts_sha256']['first_divergence.pt'] = hashlib.sha256((output / 'first_divergence.pt').read_bytes()).hexdigest()
    (output / 'audit.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


class avg_pc_closed_loop_ClosedLoopLearner(avg_pc_stream_PCStreamLearner):
    """Own sampler and action/update handshake around the verified PC graph."""

    def __init__(self, config: dict[str, Any], initial: dict[str, Any], rng_state: torch.Tensor):
        super().__init__(config, initial)
        self.generator = torch.Generator(device='cpu')
        self.generator.set_state(rng_state)
        self.pending: dict[str, torch.Tensor] | None = None
        self.updates = 0

    @torch.no_grad()
    def act(self, observation: np.ndarray) -> np.ndarray:
        if self.pending is not None:
            raise RuntimeError('Previous action must receive its transition before another action')
        noise = torch.empty(1, self.config['action_dim']).normal_(generator=self.generator)
        graph = avg_pc_update_PCUpdate({'config': self.config, 'parameters': {'actor': self.agent.actor.state_dict()}, 'observation': torch.as_tensor(observation), 'noise': noise}, phase='act')
        (action, log_prob) = (graph.values['actor_current.action'], graph.values['actor_current.log_prob'])
        if action.requires_grad or log_prob.requires_grad or (not bool((action.abs() <= 1).all())):
            raise AssertionError('Invalid autonomous action')
        self.pending = {'observation': torch.as_tensor(observation).clone(), 'noise': noise, 'action': action.clone(), 'log_prob': log_prob.clone()}
        return action.numpy().reshape(-1).copy()

    def learn(self, next_observation: np.ndarray, reward: float, terminated: bool) -> tuple[avg_pc_update_PCUpdate, dict[str, Any]]:
        if self.pending is None:
            raise RuntimeError('No pending action for this transition')
        pending = self.pending
        next_noise = torch.empty(1, self.config['action_dim']).normal_(generator=self.generator)
        transition = {'observation': pending['observation'], 'next_observation': torch.as_tensor(next_observation), 'reward': float(reward), 'terminated': bool(terminated)}
        (pc, before) = super().step(transition, {'current': pending['noise'], 'next': next_noise})
        if not torch.equal(pc.values['actor_current.action'], pending['action']) or not torch.equal(pc.values['actor_current.log_prob'], pending['log_prob']):
            raise AssertionError('Executed action and learning graph disagree')
        self.pending = None
        self.updates += 1
        return (pc, {'before': before, 'noise_current': pending['noise'], 'noise_next': next_noise})


def avg_pc_closed_loop_finite_state(learner: avg_pc_closed_loop_ClosedLoopLearner) -> None:
    for role in ('actor', 'critic'):
        for parameter in getattr(learner.agent, role).parameters():
            if not torch.isfinite(parameter).all() or parameter.grad is None or (not torch.isfinite(parameter.grad).all()):
                raise FloatingPointError(f'Invalid {role} parameter or gradient')
        for state in getattr(learner.agent, role + '_optimizer').state.values():
            for (field, value) in state.items():
                if not torch.isfinite(value).all():
                    raise FloatingPointError(f'Invalid optimizer {role}.{field}')
            if state['step'].item() != learner.updates:
                raise AssertionError('Optimizer step count does not match control ticks')
    if learner.agent.td_scaler.reward.count != learner.updates:
        raise AssertionError('TD-scaler update count does not match control ticks')


def avg_pc_closed_loop_normalization_state(wrapper: Any) -> dict[str, Any]:
    return avg_capture_freeze({'mean': wrapper.obs_rms.mean, 'variance': wrapper.obs_rms.var, 'count': wrapper.obs_rms.count, 'epsilon': wrapper.epsilon})


def avg_pc_closed_loop_checkpoint(path: Path, learner: avg_pc_closed_loop_ClosedLoopLearner, wrapper: Any, env: Any, step: int, observation: np.ndarray, terminated: bool, truncated: bool) -> None:
    torch.save({'schema': 'avg-pc-closed-loop-checkpoint-v1', 'config': learner.config, 'state': avg_capture_snapshot(learner.agent), 'updates': learner.updates, 'sampler_rng_state': learner.generator.get_state(), 'pending_action': learner.pending, 'step': step, 'observation': avg_capture_freeze(observation), 'normalization': avg_pc_closed_loop_normalization_state(wrapper), 'terminated': bool(terminated), 'truncated': bool(truncated), 'physics_snapshot': avg_capture_freeze({'qpos': env.unwrapped.data.qpos, 'qvel': env.unwrapped.data.qvel, 'time': env.unwrapped.data.time}), 'purpose': 'Inspection at post-update/pre-reset boundary; exact simulator resume is not implemented'}, path)


def avg_pc_closed_loop_gradient_norm(module: Any) -> float:
    return float(torch.stack([parameter.grad.detach().square().sum().double() for parameter in module.parameters()]).sum().sqrt())


def avg_pc_closed_loop_run(output: Path, *, steps: int=10000, smoke_steps: int=100, seed: int=7, checkpoint_every: int=1000, env_factory: Any=None, hidden_units: int=256) -> dict[str, Any]:
    if steps < smoke_steps or smoke_steps <= 0 or checkpoint_every <= 0:
        raise ValueError('Require steps >= smoke_steps > 0 and checkpoint_every > 0')
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'audit.json').exists():
        raise FileExistsError(f'Preserving completed audit in {output}; choose a new --output directory')
    protocol = {'seed': seed, 'steps': steps, 'smoke_steps': smoke_steps, 'environment': 'injected test environment' if env_factory else PAPER_CONFIG['env'], 'pc_ticks': avg_pc_stream_PROTOCOL['pc_ticks'], 'eta': avg_pc_stream_PROTOCOL['eta'], 'optimizer': 'Independent PyTorch Adam, paper-selected settings', 'initialization': 'Random actor/critic; no transferred gait', 'controller': 'PCUpdate action graph; own CPU Gaussian sampler', 'observation_preprocessing': 'FlattenObservation -> NormalizeObservation', 'environment_action_postprocessing': 'tanh -> existing ClipAction wrapper', 'terminated': 'zero bootstrap; reset environment, preserve learner', 'truncated': 'bootstrap retained; reset environment, preserve learner', 'stability_gate': 'All states/losses/gradients finite; actions bounded; exact act/update recomputation; one optimizer/scaler update per control tick', 'behavioral_claim': 'Integration/stability smoke only; no gait acquisition threshold claimed'}
    (output / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)
    (env, wrapper) = (env_factory or _make_env)(PAPER_CONFIG['env'])
    start = time.monotonic()
    (completed, failure, stage_results) = (0, None, [])
    (rows, episodes, checkpoints) = ([], [], [])
    action_matches = 0
    try:
        (observation, _) = env.reset(seed=seed)
        config = asdict(AVGConfig(obs_dim=int(observation.size), action_dim=int(env.action_space.shape[0]), hidden_units=hidden_units))
        initial = avg_capture_snapshot(AVG(AVGConfig(**config)))
        sampler_initial = torch.get_rng_state().clone()
        learner = avg_pc_closed_loop_ClosedLoopLearner(config, initial, sampler_initial)
        torch.save({'config': config, 'initial': initial, 'sampler_rng_state': sampler_initial, 'normalization': avg_pc_closed_loop_normalization_state(wrapper)}, output / 'initial.pt')
        (obs_dim, action_dim) = (config['obs_dim'], config['action_dim'])
        trajectory = {'observation': np.empty((steps, obs_dim), dtype=np.float64), 'next_observation': np.empty((steps, obs_dim), dtype=np.float64), 'action': np.empty((steps, action_dim), dtype=np.float32), 'noise_current': np.empty((steps, action_dim), dtype=np.float32), 'noise_next': np.empty((steps, action_dim), dtype=np.float32), 'reward': np.empty(steps), 'terminated': np.empty(steps, dtype=bool), 'truncated': np.empty(steps, dtype=bool)}
        (ep_return, ep_length) = (0.0, 0)
        fields = ['step', 'reward', 'terminated', 'truncated', 'policy_loss', 'critic_loss', 'td_sigma', 'actor_grad_norm', 'critic_grad_norm', 'actor_update_l2', 'critic_update_l2', 'actor_feature_norm', 'critic_feature_norm', 'action_abs_max', 'elapsed_seconds']
        with (output / 'steps.csv').open('w', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            with torch.no_grad():
                for step in range(1, steps + 1):
                    action = learner.act(observation)
                    (next_observation, reward, terminated, truncated, _) = env.step(action)
                    (pc, diagnostic) = learner.learn(next_observation, float(reward), bool(terminated))
                    avg_pc_closed_loop_finite_state(learner)
                    if not np.isfinite(reward) or not np.isfinite(next_observation).all():
                        raise FloatingPointError('Nonfinite environment transition')
                    action_matches += 1
                    row = {'step': step, 'reward': float(reward), 'terminated': bool(terminated), 'truncated': bool(truncated), 'policy_loss': float(pc.values['policy_loss']), 'critic_loss': float(pc.values['critic_loss']), 'td_sigma': float(pc.values['td_sigma']), 'actor_grad_norm': avg_pc_closed_loop_gradient_norm(learner.agent.actor), 'critic_grad_norm': avg_pc_closed_loop_gradient_norm(learner.agent.critic), 'actor_feature_norm': float(pc.values['actor_current.feature_norm']), 'critic_feature_norm': float(pc.values['critic_current.feature_norm']), 'action_abs_max': float(np.abs(action).max()), 'elapsed_seconds': time.monotonic() - start}
                    for role in ('actor', 'critic'):
                        row[role + '_update_l2'] = float(torch.stack([(value - diagnostic['before'][role][name]).double().square().sum() for (name, value) in getattr(learner.agent, role).state_dict().items()]).sum().sqrt())
                    if not all((np.isfinite(value) for value in row.values())):
                        raise FloatingPointError('Nonfinite diagnostic')
                    writer.writerow(row)
                    rows.append(row)
                    index = step - 1
                    for (key, value) in [('observation', observation), ('next_observation', next_observation), ('action', action), ('reward', reward), ('terminated', terminated), ('truncated', truncated)]:
                        trajectory[key][index] = value
                    trajectory['noise_current'][index] = diagnostic['noise_current'].numpy().reshape(-1)
                    trajectory['noise_next'][index] = diagnostic['noise_next'].numpy().reshape(-1)
                    completed = step
                    ep_return += float(reward)
                    ep_length += 1
                    if terminated or truncated:
                        episodes.append({'end_step': step, 'return': ep_return, 'length': ep_length, 'terminated': bool(terminated), 'truncated': bool(truncated), 'completed': True})
                        (ep_return, ep_length) = (0.0, 0)
                    if step == smoke_steps or step == steps or step % checkpoint_every == 0:
                        name = f'checkpoint_{step:06d}.pt'
                        avg_pc_closed_loop_checkpoint(output / name, learner, wrapper, env, step, next_observation, terminated, truncated)
                        checkpoints.append(name)
                        file.flush()
                    if step in (smoke_steps, steps):
                        if not any((row['actor_update_l2'] > 0 for row in rows)) or not any((row['critic_update_l2'] > 0 for row in rows)):
                            raise AssertionError('Both roles must show actual parameter updates')
                        stage_results.append({'steps': step, 'passed': True, 'elapsed_seconds': time.monotonic() - start})
                    if step % 250 == 0 or step in (smoke_steps, steps):
                        elapsed = time.monotonic() - start
                        print(f"step={step}/{steps} episodes={len(episodes)} steps_per_second={step / elapsed:.2f} last_return={(None if not episodes else round(episodes[-1]['return'], 3))}", flush=True)
                    observation = next_observation
                    if (terminated or truncated) and step < steps:
                        (observation, _) = env.reset()
    except Exception as error:
        failure = {'type': type(error).__name__, 'message': str(error), 'completed_steps': completed}
        if 'learner' in locals():
            torch.save({'failure': failure, 'state': avg_capture_snapshot(learner.agent), 'sampler_rng_state': learner.generator.get_state(), 'pending_action': learner.pending}, output / 'failure.pt')
    finally:
        if 'trajectory' in locals():
            np.savez_compressed(output / 'trajectory.npz', **{key: value[:completed] for (key, value) in trajectory.items()})
        norm_final = avg_pc_closed_loop_normalization_state(wrapper)
        env.close()
    if 'ep_length' in locals() and ep_length:
        episodes.append({'end_step': completed, 'return': ep_return, 'length': ep_length, 'terminated': False, 'truncated': False, 'completed': False})
    with (output / 'episodes.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=['end_step', 'return', 'length', 'terminated', 'truncated', 'completed'])
        writer.writeheader()
        writer.writerows(episodes)
    elapsed = time.monotonic() - start
    completed_episodes = [episode for episode in episodes if episode['completed']]
    returns = [episode['return'] for episode in completed_episodes]
    report = {'schema': 'avg-pc-closed-loop-audit-v1', 'passed': failure is None and completed == steps, 'protocol': protocol, 'steps_completed': completed, 'stages': stage_results, 'failure': failure, 'action_update_exact_matches': action_matches, 'completed_episodes': len(returns), 'return_first_10_mean': float(np.mean(returns[:10])) if returns else None, 'return_last_10_mean': float(np.mean(returns[-10:])) if returns else None, 'return_max': float(np.max(returns)) if returns else None, 'episode_length_max': max((episode['length'] for episode in completed_episodes), default=0), 'wall_seconds': elapsed, 'steps_per_second': completed / elapsed, 'normalization_final_count': norm_final['count'], 'checkpoints': checkpoints, 'versions': {'torch': str(torch.__version__), 'numpy': np.__version__}, 'sources_sha256': {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in ('main_flow.py', 'main_flow.py', 'main_flow.py', 'main_flow.py', 'main_flow.py')}, 'limitations': ['One-seed 100/10000-step integration and stability run, not paper-scale gait acquisition.', 'Environment resets only on termination/truncation; learner/Adam/scaler are retained.', 'PyTorch Adam and floating-point native math remain; no hardware or fixed-point claim.', 'Inspection checkpoints do not establish exact simulator resume.']}
    for metric in ('policy_loss', 'critic_loss', 'td_sigma', 'actor_grad_norm', 'critic_grad_norm', 'actor_feature_norm', 'critic_feature_norm'):
        values = [row[metric] for row in rows]
        report[metric] = {'min': min(values), 'max': max(values), 'first_100_mean': float(np.mean(values[:100])), 'last_100_mean': float(np.mean(values[-100:]))} if values else None
    if env_factory is None:
        report['versions'].update({name: importlib.metadata.version(name) for name in ('gymnasium', 'mujoco')})
    artifacts = ['protocol.json', 'initial.pt', 'steps.csv', 'episodes.csv', 'trajectory.npz', *checkpoints]
    if failure is not None and (output / 'failure.pt').exists():
        artifacts.append('failure.pt')
    report['artifacts_sha256'] = {name: hashlib.sha256((output / name).read_bytes()).hexdigest() for name in artifacts if (output / name).exists()}
    (output / 'audit.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARTIFACT = ROOT / "runs" / "smoke_test_cartpole" / "cartpole_five_role_smoke.npz"
ENGINE_KERNELS = ["encoder", "transition", "decoder", "policy", "value"]


# Inlined topology-manifest and Python-reference testbench generation.
Q_BITS = 14
FRAC_BITS = 10
Q_MIN = -(1 << (Q_BITS - 1))
Q_MAX = (1 << (Q_BITS - 1)) - 1


def artifact_q_format(meta: dict[str, object]) -> tuple[int, int, str]:
    transfer = meta.get("transfer")
    numeric = transfer.get("numeric", "q4.10") if isinstance(transfer, dict) else "q4.10"
    match = re.fullmatch(r"q(\d+)\.(\d+)", str(numeric))
    if match is None:
        return Q_BITS, FRAC_BITS, "q4_10"
    integer_bits, frac_bits = (int(value) for value in match.groups())
    q_bits = 1 + integer_bits + frac_bits
    return q_bits, frac_bits, f"q{integer_bits}_{frac_bits}"


def parse_widths(value: str) -> list[int]:
    widths = [int(part.strip()) for part in value.split(",") if part.strip()]
    if len(widths) < 2:
        raise argparse.ArgumentTypeError("expected at least two comma-separated layer widths")
    if any(width <= 0 for width in widths):
        raise argparse.ArgumentTypeError("layer widths must be positive")
    return widths


def centered_window(length: int, center_num: int, center_den: int, count: int) -> list[int]:
    if length <= 0 or count <= 0:
        return []
    if count >= length:
        return list(range(length))
    center = int(round(center_num / max(center_den, 1)))
    start = center - (count // 2)
    start = max(0, min(start, length - count))
    return list(range(start, start + count))


def layer_pair_edges(lower_width: int, upper_width: int, degree: int) -> list[dict[str, int]]:
    """Return bidirectional local-window edges for a lower/upper layer pair.

    Edge entries are unique lower-to-upper weight connections. The bidirectional
    constraint means every lower neuron chooses nearby upper neurons and every
    upper neuron chooses nearby lower neurons; the union is used.
    """
    edge_set: set[tuple[int, int]] = set()
    for lower_idx in range(lower_width):
        center_num = lower_idx * max(upper_width - 1, 0)
        center_den = max(lower_width - 1, 1)
        for upper_idx in centered_window(upper_width, center_num, center_den, degree):
            edge_set.add((lower_idx, upper_idx))
    for upper_idx in range(upper_width):
        center_num = upper_idx * max(lower_width - 1, 0)
        center_den = max(upper_width - 1, 1)
        for lower_idx in centered_window(lower_width, center_num, center_den, degree):
            edge_set.add((lower_idx, upper_idx))
    return [
        {"lower": lower_idx, "upper": upper_idx}
        for lower_idx, upper_idx in sorted(edge_set)
    ]

def build_manifest(widths: list[int], degree: int, networks: int) -> dict[str, object]:
    pairs = []
    total_active = 0
    total_possible = 0
    for layer_idx in range(len(widths) - 1):
        lower_width = widths[layer_idx]
        upper_width = widths[layer_idx + 1]
        edges = layer_pair_edges(lower_width, upper_width, degree)
        possible = lower_width * upper_width
        active = len(edges)
        total_active += active
        total_possible += possible
        pairs.append(
            {
                "from_layer": layer_idx,
                "to_layer": layer_idx + 1,
                "lower_width": lower_width,
                "upper_width": upper_width,
                "degree": degree,
                "active_edges": active,
                "possible_edges": possible,
                "density": active / possible if possible else 0.0,
                "edges": edges,
            }
        )
    logical_neurons_per_network = sum(widths)
    return {
        "topology": "local_neighbor_pc",
        "numeric": "q4_10",
        "widths": widths,
        "layers": len(widths),
        "networks": networks,
        "degree": degree,
        "logical_neurons_per_network": logical_neurons_per_network,
        "logical_neurons_total": logical_neurons_per_network * networks,
        "active_edges_per_network": total_active,
        "possible_edges_per_network": total_possible,
        "edge_density": total_active / total_possible if total_possible else 0.0,
        "preserves": {
            "pc_equations": True,
            "q4_10": True,
            "parallel_neuron_updates": True,
            "mutable_state_and_weights": True,
            "shared_arithmetic": False,
        },
        "physical_intent": {
            "placement": "layer rows or columns preserve neuron index order",
            "routing": "only adjacent-layer local-window wires cross between neighboring physical layers",
            "main_flow": "main_flow.py",
        },
        "layer_pairs": pairs,
    }

def artifact_role_spec(meta: dict[str, object], kernel: str) -> dict[str, object] | None:
    roles = meta.get("roles")
    if not isinstance(roles, dict):
        return None
    spec = roles.get(kernel)
    if not isinstance(spec, dict):
        return None
    return spec

def kernel_act_kinds(kernel: str, widths: list[int], meta: dict[str, object] | None = None) -> list[int]:
    if meta is not None:
        spec = artifact_role_spec(meta, kernel)
        if spec is not None and "act_kinds" in spec:
            act_kinds = [int(v) for v in spec["act_kinds"]]  # type: ignore[index]
            if len(act_kinds) != len(widths):
                raise ValueError(f"act_kinds for {kernel} must match widths")
            return act_kinds
    if kernel in {"value", "policy"}:
        return [1, 0, 0]
    if kernel in {"transition", "encoder", "decoder"}:
        return [0, 1, 0]
    return [1 for _ in widths]

def build_artifact_manifest(artifact: Path, kernel: str, degree: int, networks: int) -> dict[str, object]:
    data = np.load(artifact, allow_pickle=False)
    meta = json.loads(str(data["meta_json"]))
    q_bits, frac_bits, numeric_name = artifact_q_format(meta)
    q_min = -(1 << (q_bits - 1))
    q_max = (1 << (q_bits - 1)) - 1

    def quantize(value: float) -> int:
        return int(np.clip(np.rint(float(value) * (1 << frac_bits)), q_min, q_max))
    hidden = int(meta["hidden"])
    widths = kernel_widths(kernel, hidden, meta)
    manifest = build_manifest(widths, degree, networks)

    weight_arrays = [
        np.asarray(data[f"{kernel}_W{idx}"], dtype=np.float64)
        for idx in range(len(widths) - 1)
    ]
    bias_arrays = [
        np.asarray(data[f"{kernel}_b{idx}"], dtype=np.float64)
        for idx in range(len(widths) - 1)
    ]
    bias_arrays.append(np.zeros(widths[-1], dtype=np.float64))
    network_weights = []
    network_biases = []
    for network in range(networks):
        net_weights = []
        net_biases = []
        for idx in range(len(widths) - 1):
            weight_name = f"{kernel}_net{network}_W{idx}"
            bias_name = f"{kernel}_net{network}_b{idx}"
            net_weights.append(
                np.asarray(
                    data[weight_name] if weight_name in data.files else weight_arrays[idx],
                    dtype=np.float64,
                )
            )
            net_biases.append(
                np.asarray(
                    data[bias_name] if bias_name in data.files else bias_arrays[idx],
                    dtype=np.float64,
                )
            )
        net_biases.append(np.zeros(widths[-1], dtype=np.float64))
        network_weights.append(net_weights)
        network_biases.append(net_biases)

    pairs = manifest["layer_pairs"]
    assert isinstance(pairs, list)
    total_active = 0
    total_possible = 0
    for idx, pair in enumerate(pairs):
        assert isinstance(pair, dict)
        weights = weight_arrays[idx]
        expected_shape = (widths[idx], widths[idx + 1])
        if weights.shape != expected_shape:
            raise ValueError(f"{kernel}_W{idx} shape {weights.shape} != {expected_shape}")
        mask_name = f"{kernel}_mask{idx}"
        if mask_name in data.files:
            mask = np.asarray(data[mask_name], dtype=np.float64)
            if mask.shape != expected_shape:
                raise ValueError(f"{mask_name} shape {mask.shape} != {expected_shape}")
            edges = [
                {"lower": int(lower), "upper": int(upper)}
                for lower, upper in zip(*np.nonzero(mask))
            ]
            pair["edges"] = edges
            pair["active_edges"] = len(edges)
            pair["density"] = len(edges) / int(pair["possible_edges"]) if int(pair["possible_edges"]) else 0.0
        edges = pair["edges"]
        assert isinstance(edges, list)
        for edge in edges:
            assert isinstance(edge, dict)
            edge["weight_q"] = quantize(weights[int(edge["lower"]), int(edge["upper"])])
            edge["weight_q_by_network"] = [
                quantize(
                    network_weights[network][idx][
                        int(edge["lower"]), int(edge["upper"])
                    ]
                )
                for network in range(networks)
            ]
        total_active += int(pair["active_edges"])
        total_possible += int(pair["possible_edges"])

    manifest["source_artifact"] = str(artifact)
    manifest["numeric"] = numeric_name
    manifest["q_bits"] = q_bits
    manifest["frac_bits"] = frac_bits
    manifest["source_kernel"] = kernel
    manifest["active_edges_per_network"] = total_active
    manifest["possible_edges_per_network"] = total_possible
    manifest["edge_density"] = total_active / total_possible if total_possible else 0.0
    manifest["act_kinds"] = kernel_act_kinds(kernel, widths, meta)
    role_spec = artifact_role_spec(meta, kernel)
    manifest["output_activation"] = (
        str(role_spec.get("output_activation", "linear"))
        if role_spec is not None
        else "linear"
    )
    manifest["init_bias_q"] = [
        [quantize(value) for value in bias]
        for bias in bias_arrays
    ]
    manifest["init_bias_q_by_network"] = [
        [
            [quantize(value) for value in bias]
            for bias in network_biases[network]
        ]
        for network in range(networks)
    ]
    return manifest

def write_markdown(path: Path, manifest: dict[str, object]) -> None:
    pairs = manifest["layer_pairs"]
    assert isinstance(pairs, list)
    lines = [
        "# Local-Neighbor PC Topology",
        "",
        f"- topology: `{manifest['topology']}`",
        f"- numeric: `{manifest['numeric']}`",
        f"- widths: `{manifest['widths']}`",
        f"- layers: `{manifest['layers']}`",
        f"- networks: `{manifest['networks']}`",
        f"- degree: `{manifest['degree']}`",
        f"- logical neurons per network: `{manifest['logical_neurons_per_network']}`",
        f"- logical neurons total: `{manifest['logical_neurons_total']}`",
        f"- active edges per network: `{manifest['active_edges_per_network']}`",
        f"- possible edges per network: `{manifest['possible_edges_per_network']}`",
        f"- edge density: `{manifest['edge_density']}`",
        "",
        "This is a graph contract for the local-neighbor PC branch. It does not",
        "replace the current routed K8-chain baseline.",
        "",
        "## Layer Pair Summary",
        "",
        "| Pair | Shape | Active Edges | Possible Edges | Density |",
        "| ---: | --- | ---: | ---: | ---: |",
    ]
    for pair in pairs:
        assert isinstance(pair, dict)
        lines.append(
            "| "
            f"`{pair['from_layer']}->{pair['to_layer']}` | "
            f"`{pair['lower_width']}x{pair['upper_width']}` | "
            f"`{pair['active_edges']}` | "
            f"`{pair['possible_edges']}` | "
            f"`{pair['density']}` |"
        )
    lines.extend(
        [
            "",
            "## Preserved Contract",
            "",
            "- PC equations are unchanged.",
            "- Q4.10 remains the numeric baseline.",
            "- Neuron/layer updates remain parallel and independent.",
            "- State and weights remain mutable.",
            "- Shared arithmetic/MAC serialization is explicitly not part of this branch.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="ascii")

Q_ONE = 1 << FRAC_BITS

def q_sat(value: int) -> int:
    return max(Q_MIN, min(Q_MAX, int(value)))

def q_add(a: int, b: int) -> int:
    return q_sat(a + b)

def q_sub(a: int, b: int) -> int:
    return q_sat(a - b)

def q_mul(a: int, b: int) -> int:
    product = int(a) * int(b)
    half = 1 << (FRAC_BITS - 1)
    magnitude = (abs(product) + half) >> FRAC_BITS
    return q_sat(magnitude if product >= 0 else -magnitude)

def q_phi(value: int, act_kind: int) -> int:
    if act_kind == 1:
        return 0 if value < 0 else value
    return value

def q_phi_prime(value: int, act_kind: int) -> int:
    if act_kind == 1:
        return Q_ONE if value > 0 else 0
    return Q_ONE

def q_from_float(value: float) -> int:
    return q_sat(round(value * Q_ONE))

def simulate(
    manifest: dict[str, object],
    *,
    ticks: int,
    act_kind: int,
    gamma_q: int,
    alpha_q: int,
    learn: bool,
    initial_x_q: dict[int, list[int]] | None = None,
) -> tuple[
    list[list[list[int]]],
    list[list[list[int]]],
    list[list[list[int]]],
    list[list[list[int]]],
    list[int],
]:
    widths = [int(v) for v in manifest["widths"]]  # type: ignore[index]
    layers = len(widths)
    max_width = max(widths)
    pairs = manifest["layer_pairs"]
    assert isinstance(pairs, list)
    edge_lists: list[list[tuple[int, int]]] = []
    for pair in pairs:
        assert isinstance(pair, dict)
        edges = pair["edges"]
        assert isinstance(edges, list)
        edge_lists.append([(int(edge["lower"]), int(edge["upper"])) for edge in edges])  # type: ignore[index]
    act_kinds = [int(v) for v in manifest.get("act_kinds", [act_kind for _ in range(layers)])]  # type: ignore[arg-type]
    if len(act_kinds) != layers:
        raise ValueError("act_kinds must match layer count")

    x = [[0 for _ in range(max_width)] for _ in range(layers)]
    eps = [[0 for _ in range(max_width)] for _ in range(layers)]
    raw_bias = manifest.get("init_bias_q")
    if raw_bias is None:
        bias = [[0 for _ in range(max_width)] for _ in range(layers)]
    else:
        bias = [
            [int(v) for v in row] + [0] * (max_width - len(row))  # type: ignore[arg-type]
            for row in raw_bias  # type: ignore[union-attr]
        ]
    weights = [
        [int(edge.get("weight_q", Q_ONE)) for edge in edges]  # type: ignore[union-attr]
        for edges in [pair["edges"] for pair in pairs]  # type: ignore[index]
    ]

    default_init = [
        q_from_float(1.0),
        q_from_float(-0.5),
        q_from_float(0.25),
        q_from_float(0.0),
        q_from_float(0.75),
        q_from_float(-1.0),
        q_from_float(0.125),
        q_from_float(0.5),
    ]
    init = default_init[: widths[0]]
    if initial_x_q is None:
        for idx, value in enumerate(init):
            x[0][idx] = value
    else:
        init = []
        for layer_idx, values in initial_x_q.items():
            if layer_idx < 0 or layer_idx >= layers:
                raise ValueError(f"initial layer {layer_idx} outside layer range")
            if len(values) > widths[layer_idx]:
                raise ValueError(f"too many initial values for layer {layer_idx}")
            for idx, value in enumerate(values):
                x[layer_idx][idx] = q_sat(value)

    x_trace: list[list[list[int]]] = []
    eps_trace: list[list[list[int]]] = []
    bias_trace: list[list[list[int]]] = []
    weight_trace: list[list[list[int]]] = []

    for _ in range(ticks):
        mu = [[bias[l][i] for i in range(max_width)] for l in range(layers)]
        back = [[0 for _ in range(max_width)] for _ in range(layers)]
        next_eps = [[0 for _ in range(max_width)] for _ in range(layers)]
        next_x = [[0 for _ in range(max_width)] for _ in range(layers)]

        for lp, edges in enumerate(edge_lists):
            for edge_idx, (lower, upper) in enumerate(edges):
                mu[lp + 1][upper] = q_add(
                    mu[lp + 1][upper],
                    q_mul(weights[lp][edge_idx], q_phi(x[lp][lower], act_kinds[lp])),
                )

        for layer_idx, width in enumerate(widths):
            for idx in range(width):
                next_eps[layer_idx][idx] = q_sub(x[layer_idx][idx], mu[layer_idx][idx])

        for lp, edges in enumerate(edge_lists):
            for edge_idx, (lower, upper) in enumerate(edges):
                back[lp][lower] = q_add(back[lp][lower], q_mul(weights[lp][edge_idx], next_eps[lp + 1][upper]))

        for layer_idx, width in enumerate(widths):
            for idx in range(width):
                next_x[layer_idx][idx] = q_add(x[layer_idx][idx], q_mul(gamma_q, q_sub(q_mul(q_phi_prime(x[layer_idx][idx], act_kinds[layer_idx]), back[layer_idx][idx]), next_eps[layer_idx][idx])))

        if learn:
            for layer_idx, width in enumerate(widths):
                for idx in range(width):
                    bias[layer_idx][idx] = q_add(bias[layer_idx][idx], q_mul(alpha_q, next_eps[layer_idx][idx]))
            for lp, edges in enumerate(edge_lists):
                for edge_idx, (lower, upper) in enumerate(edges):
                    weights[lp][edge_idx] = q_add(
                        weights[lp][edge_idx],
                        q_mul(q_mul(alpha_q, next_eps[lp + 1][upper]), q_phi(x[lp][lower], act_kinds[lp])),
                    )

        x = next_x
        eps = next_eps
        x_trace.append([row[:] for row in x])
        eps_trace.append([row[:] for row in eps])
        bias_trace.append([row[:] for row in bias])
        weight_trace.append([row[:] for row in weights])

    return x_trace, eps_trace, bias_trace, weight_trace, init[: widths[0]]

def write_tb(path: Path, *, module: str, manifest: dict[str, object], ticks: int, act_kind: int, gamma_q: int, alpha_q: int, learn: bool) -> None:
    widths = [int(v) for v in manifest["widths"]]  # type: ignore[index]
    networks = int(manifest["networks"])
    max_width = max(widths)
    net_addr_w = clog2_width(networks)
    layer_addr_w = clog2_width(len(widths))
    idx_addr_w = clog2_width(max_width)
    pairs = manifest["layer_pairs"]
    assert isinstance(pairs, list)
    edge_counts = [int(pair["active_edges"]) for pair in pairs]  # type: ignore[index]
    active_edges_total = int(manifest["active_edges_per_network"])
    logical_neurons_total = int(manifest["logical_neurons_total"])
    x_trace, eps_trace, bias_trace, weight_trace, init = simulate(
        manifest,
        ticks=ticks,
        act_kind=act_kind,
        gamma_q=gamma_q,
        alpha_q=alpha_q,
        learn=learn,
    )
    tb_module = f"tb_{module}_learn_equiv" if learn else f"tb_{module}_equiv"

    lines = [
        "`timescale 1ns/1ps",
        "`default_nettype none",
        "",
        f"module {tb_module};",
        "  logic clk = 1'b0;",
        "  logic rst_n = 1'b0;",
        "  logic state_reset_i = 1'b0;",
        "  logic tick_i = 1'b0;",
        f"  logic learn_enable_i = 1'b{1 if learn else 0};",
        f"  logic signed [13:0] alpha_q_i = {sv_q(alpha_q)};",
        f"  logic signed [13:0] gamma_q_i = {sv_q(gamma_q)};",
        "  logic load_x_i = 1'b0;",
        f"  logic [{net_addr_w - 1}:0] load_network_i = '0;",
        f"  logic [{layer_addr_w - 1}:0] load_layer_i = '0;",
        f"  logic [{idx_addr_w - 1}:0] load_index_i = '0;",
        "  logic signed [13:0] load_value_q_i = 14'sd0;",
        "  logic tick_o;",
        f"  logic signed [{networks * max_width * 14 - 1}:0] final_x_flat_q_o;",
        f"  logic signed [{networks * len(widths) * max_width * 14 - 1}:0] all_x_flat_q_o;",
        "  logic [31:0] active_edges_per_network_o;",
        "  logic [31:0] logical_neurons_total_o;",
        "",
        "  always #5 clk = ~clk;",
        "",
        f"  {module} #(.ACT_KIND({act_kind})) dut (",
        "    .clk(clk),",
        "    .rst_n(rst_n),",
        "    .state_reset_i(state_reset_i),",
        "    .tick_i(tick_i),",
        "    .learn_enable_i(learn_enable_i),",
        "    .alpha_q_i(alpha_q_i),",
        "    .gamma_q_i(gamma_q_i),",
        "    .load_x_i(load_x_i),",
        "    .load_network_i(load_network_i),",
        "    .load_layer_i(load_layer_i),",
        "    .load_index_i(load_index_i),",
        "    .load_value_q_i(load_value_q_i),",
        "    .tick_o(tick_o),",
        "    .final_x_flat_q_o(final_x_flat_q_o),",
        "    .all_x_flat_q_o(all_x_flat_q_o),",
        "    .active_edges_per_network_o(active_edges_per_network_o),",
        "    .logical_neurons_total_o(logical_neurons_total_o)",
        "  );",
        "",
        f"  task automatic load_x(input logic [{layer_addr_w - 1}:0] layer, input logic [{idx_addr_w - 1}:0] idx, input logic signed [13:0] value);",
        "    begin",
        "      @(negedge clk);",
        "      load_network_i = '0;",
        "      load_layer_i = layer;",
        "      load_index_i = idx;",
        "      load_value_q_i = value;",
        "      load_x_i = 1'b1;",
        "      @(posedge clk);",
        "      @(negedge clk);",
        "      load_x_i = 1'b0;",
        "    end",
        "  endtask",
        "",
        "  task automatic do_tick;",
        "    begin",
        "      @(negedge clk);",
        "      tick_i = 1'b1;",
        "      @(posedge clk);",
        "      @(negedge clk);",
        "      tick_i = 1'b0;",
        "      for (int wait_cycle = 0; wait_cycle < 100000; wait_cycle++) begin",
        "        @(posedge clk);",
        "        if (tick_o) begin",
        "          @(negedge clk);",
        "          #1;",
        "          return;",
        "        end",
        "      end",
        "      $fatal(1, \"timeout waiting for tick_o\");",
        "      #1;",
        "    end",
        "  endtask",
        "",
        "  initial begin",
        "    repeat (2) @(posedge clk);",
        "    rst_n = 1'b1;",
        "    repeat (1) @(posedge clk);",
        "",
        f"    if (active_edges_per_network_o !== 32'd{active_edges_total}) $fatal(1, \"edge count mismatch\");",
        f"    if (logical_neurons_total_o !== 32'd{logical_neurons_total}) $fatal(1, \"neuron count mismatch\");",
    ]
    for idx, value in enumerate(init):
        lines.append(f"    load_x({layer_addr_w}'d0, {idx_addr_w}'d{idx}, {sv_q(value)});")
    lines.append("")

    for tick_idx in range(ticks):
        lines.extend([f"    do_tick;  // Python reference tick {tick_idx + 1}"])
        for layer_idx, width in enumerate(widths):
            for idx in range(width):
                x_expected = x_trace[tick_idx][layer_idx][idx]
                eps_expected = eps_trace[tick_idx][layer_idx][idx]
                lines.append(
                    f"    if (dut.x_state_q[0][{layer_idx}][{idx}] !== {sv_q(x_expected)}) "
                    f"$fatal(1, \"x mismatch tick {tick_idx + 1} l{layer_idx} i{idx}: got %0d\", dut.x_state_q[0][{layer_idx}][{idx}]);"
                )
                lines.append(
                    f"    if (dut.eps_q[0][{layer_idx}][{idx}] !== {sv_q(eps_expected)}) "
                    f"$fatal(1, \"eps mismatch tick {tick_idx + 1} l{layer_idx} i{idx}: got %0d\", dut.eps_q[0][{layer_idx}][{idx}]);"
                )
                if learn:
                    bias_expected = bias_trace[tick_idx][layer_idx][idx]
                    lines.append(
                        f"    if (dut.bias_q[0][{layer_idx}][{idx}] !== {sv_q(bias_expected)}) "
                        f"$fatal(1, \"bias mismatch tick {tick_idx + 1} l{layer_idx} i{idx}: got %0d\", dut.bias_q[0][{layer_idx}][{idx}]);"
                    )
        if learn:
            for pair_idx, edge_count in enumerate(edge_counts):
                for edge_idx in range(edge_count):
                    weight_expected = weight_trace[tick_idx][pair_idx][edge_idx]
                    lines.append(
                        f"    if (dut.weight_q[0][{pair_idx}][{edge_idx}] !== {sv_q(weight_expected)}) "
                        f"$fatal(1, \"weight mismatch tick {tick_idx + 1} pair{pair_idx} e{edge_idx}: got %0d\", dut.weight_q[0][{pair_idx}][{edge_idx}]);"
                    )
        lines.append("")

    lines.extend(
        [
            f"    $display(\"PASS {tb_module}\");",
            "    $finish;",
            "  end",
            "endmodule",
            "",
            "`default_nettype wire",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="ascii")



def sv_ident(value: str) -> str:
    out = re.sub(r"[^a-zA-Z0-9_$]", "_", value)
    if not out or out[0].isdigit():
        out = "_" + out
    return out


def run(cmd: list[str], *, env: dict[str, str] | None = None) -> None:
    print("+ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)


def run_verilator_test(
    testbench: Path,
    top_module: str,
    extra_args: list[str],
    *,
    env: dict[str, str] | None = None,
) -> None:
    environment = os.environ.copy() if env is None else env
    verilator = shutil.which("verilator")
    compiler = shutil.which("g++")
    if verilator is None or compiler is None:
        missing = [
            name for name, path in (("verilator", verilator), ("g++", compiler))
            if path is None
        ]
        raise SystemExit(
            "ERROR: required HDL test tools not found: "
            + ", ".join(missing)
            + ". Install Verilator and g++ to run simulations."
        )

    mdir = Path(environment.get("VERILATOR_MDIR", "obj_dir"))
    if not mdir.is_absolute():
        mdir = ROOT / mdir
    mdir.mkdir(parents=True, exist_ok=True)
    binary = mdir / f"V{top_module}"
    dpi_source = mdir / "dpi_casts.cc"
    dpi_source.write_text(
        """#include <stdint.h>
#include <string.h>

extern "C" {

uint32_t real_to_f32(double r) {
    float f = (float)r;
    uint32_t u;
    memcpy(&u, &f, sizeof u);
    return u;
}

double f32_to_real(uint32_t u) {
    float f;
    memcpy(&f, &u, sizeof f);
    return (double)f;
}

} // extern "C"
""",
        encoding="ascii",
    )

    flags = [
        "-sv", "--binary", "--timing", "-Wno-fatal",
        "-Wno-TIMESCALEMOD", "-Wno-WIDTHTRUNC", "-Wno-WIDTHEXPAND",
        "-Wno-DECLFILENAME", "-Wno-GENUNNAMED", "-Wno-VARHIDDEN",
        "-Wno-PROCASSINIT", "-Wno-UNUSEDSIGNAL", "-Wno-UNOPTFLAT",
        "-Wno-UNSIGNED", "-Wno-UNDRIVEN", "-Wno-LATCH",
        "-Wno-WIDTHCONCAT", "--Mdir", str(mdir),
    ]
    env_options = (
        ("VERILATOR_BUILD_JOBS", "--build-jobs"),
        ("VERILATOR_VERILATE_JOBS", "--verilate-jobs"),
        ("VERILATOR_THREADS", "--threads"),
        ("VERILATOR_OUTPUT_SPLIT", "--output-split"),
        ("VERILATOR_OUTPUT_SPLIT_CFUNCS", "--output-split-cfuncs"),
    )
    for variable, option in env_options:
        value = environment.get(variable)
        if value:
            flags.extend([option, value])

    if environment.get("VERILATOR_REUSE_BINARY") != "1" or not binary.is_file():
        command = [
            verilator,
            *flags,
            *extra_args,
            str(testbench if testbench.is_absolute() else ROOT / testbench),
            "--top-module",
            top_module,
            "--exe",
            str(dpi_source),
        ]
        run(command, env=environment)
    run([str(binary)], env=environment)


def write_topology_manifest(
    *,
    artifact: Path | None,
    kernel: str | None,
    widths: list[int] | None,
    degree: int,
    networks: int,
    out_json: Path,
    out_md: Path,
) -> dict[str, object]:
    if degree <= 0:
        raise ValueError("--degree must be positive")
    if networks <= 0:
        raise ValueError("--networks must be positive")
    if (artifact is None) != (kernel is None):
        raise ValueError("artifact and kernel must be provided together")
    if artifact is None and widths is None:
        raise ValueError("provide either widths or artifact/kernel")
    if artifact is not None and kernel is not None:
        manifest = build_artifact_manifest(artifact, kernel, degree, networks)
    else:
        assert widths is not None
        if len(widths) < 2 or any(width <= 0 for width in widths):
            raise ValueError("widths must contain at least two positive layer sizes")
        manifest = build_manifest(widths, degree, networks)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(manifest, indent=2) + "\n", encoding="ascii")
    write_markdown(out_md, manifest)
    print(
        json.dumps(
            {
                key: manifest[key]
                for key in (
                    "widths",
                    "layers",
                    "networks",
                    "degree",
                    "logical_neurons_total",
                    "active_edges_per_network",
                    "possible_edges_per_network",
                    "edge_density",
                )
            },
            indent=2,
        )
    )
    return manifest


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def clog2_width(value: int) -> int:
    width = 1
    span = 2
    while span < max(value, 1):
        width += 1
        span <<= 1
    return width


def sv_q(value: int) -> str:
    return f"-14'sd{abs(int(value))}" if int(value) < 0 else f"14'sd{int(value)}"


def load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="ascii"))

def write_pkg(path: Path, *, module: str, manifest: dict[str, object]) -> None:
    widths = [int(v) for v in manifest["widths"]]  # type: ignore[index]
    pairs = manifest["layer_pairs"]
    assert isinstance(pairs, list)
    edge_counts = [int(pair["active_edges"]) for pair in pairs]  # type: ignore[index]
    max_edges = max(edge_counts) if edge_counts else 1
    layers = len(widths)
    max_width = max(widths)
    edge_addr_w = clog2_width(max_width)
    act_kinds = [int(v) for v in manifest.get("act_kinds", [1 for _ in range(layers)])]  # type: ignore[arg-type]
    if len(act_kinds) != layers:
        raise ValueError("act_kinds must match layer count")
    networks = int(manifest["networks"])
    raw_bias_by_network = manifest.get("init_bias_q_by_network")
    if raw_bias_by_network is None:
        raw_bias = manifest.get("init_bias_q")
        base_bias = (
            [[0 for _ in range(max_width)] for _ in range(layers)]
            if raw_bias is None
            else [
                [int(v) for v in row] + [0] * (max_width - len(row))  # type: ignore[arg-type]
                for row in raw_bias  # type: ignore[union-attr]
            ]
        )
        init_bias = [[row.copy() for row in base_bias] for _ in range(networks)]
    else:
        init_bias = [
            [
                [int(v) for v in row] + [0] * (max_width - len(row))
                for row in network_rows
            ]
            for network_rows in raw_bias_by_network  # type: ignore[union-attr]
        ]

    lines = [
        "`timescale 1ns/1ps",
        "`default_nettype none",
        "",
        f"package {module}_pkg;",
        "  typedef logic signed [13:0] q_t;",
        "  typedef logic signed [27:0] qwide_t;",
        "  typedef struct packed {",
        f"    logic [{edge_addr_w - 1}:0] lower;",
        f"    logic [{edge_addr_w - 1}:0] upper;",
        "  } edge_t;",
        "",
        "  localparam int FRAC_BITS = 10;",
        "  localparam q_t Q_ZERO = 14'sd0;",
        "  localparam q_t Q_ONE = 14'sd1024;",
        "  localparam q_t Q_MAX = 14'sh1fff;",
        "  localparam q_t Q_MIN = 14'sh2000;",
        f"  localparam int LAYERS = {layers};",
        f"  localparam int NETWORKS = {networks};",
        f"  localparam int DEGREE = {int(manifest['degree'])};",
        f"  localparam int MAX_WIDTH = {max_width};",
        f"  localparam int MAX_EDGES = {max_edges};",
        "",
        f"  localparam int WIDTHS [0:{layers - 1}] = '{{{', '.join(str(v) for v in widths)}}};",
        f"  localparam int ACT_KINDS [0:{layers - 1}] = '{{{', '.join(str(v) for v in act_kinds)}}};",
        f"  localparam int EDGE_COUNTS [0:{layers - 2}] = '{{{', '.join(str(v) for v in edge_counts)}}};",
        "",
        f"  localparam edge_t EDGES [0:{layers - 2}][0:{max_edges - 1}] = '{{",
    ]
    for pair_idx, pair in enumerate(pairs):
        assert isinstance(pair, dict)
        edges = pair["edges"]
        assert isinstance(edges, list)
        edge_items = []
        for edge in edges:
            assert isinstance(edge, dict)
            edge_items.append(f"'{{{edge_addr_w}'d{int(edge['lower'])}, {edge_addr_w}'d{int(edge['upper'])}}}")
        while len(edge_items) < max_edges:
            edge_items.append(f"'{{{edge_addr_w}'d0, {edge_addr_w}'d0}}")
        suffix = "," if pair_idx != len(pairs) - 1 else ""
        edge_text = ",\n      ".join(edge_items)
        lines.append(f"    '{{{edge_text}}}{suffix}")
    lines.extend(
        [
            "  };",
            "",
            f"  localparam q_t INIT_WEIGHT_Q [0:{networks - 1}][0:{layers - 2}][0:{max_edges - 1}] = '{{",
        ]
    )
    for network in range(networks):
        pair_rows = []
        for pair in pairs:
            assert isinstance(pair, dict)
            edges = pair["edges"]
            assert isinstance(edges, list)
            weight_items = []
            for edge in edges:
                assert isinstance(edge, dict)
                by_network = edge.get("weight_q_by_network")
                value = (
                    int(by_network[network])  # type: ignore[index]
                    if isinstance(by_network, list)
                    else int(edge.get("weight_q", 1024))
                )
                weight_items.append(sv_q(value))
            while len(weight_items) < max_edges:
                weight_items.append("14'sd0")
            weight_text = ",\n        ".join(weight_items)
            pair_rows.append(f"'{{{weight_text}}}")
        suffix = "," if network != networks - 1 else ""
        pair_text = ",\n      ".join(pair_rows)
        lines.append(f"    '{{{pair_text}}}{suffix}")
    lines.extend(
        [
            "  };",
            "",
            f"  localparam q_t INIT_BIAS_Q [0:{networks - 1}][0:{layers - 1}][0:{max_width - 1}] = '{{",
        ]
    )
    for network, network_rows in enumerate(init_bias):
        layer_rows = []
        for row in network_rows:
            items = [sv_q(value) for value in row[:max_width]]
            layer_rows.append(f"'{{{', '.join(items)}}}")
        suffix = "," if network != networks - 1 else ""
        lines.append(f"    '{{{', '.join(layer_rows)}}}{suffix}")
    lines.extend(
        [
            "  };",
            "",
            "  function automatic q_t q_sat(input qwide_t value);",
            "    begin",
            "      if (value > $signed({{14{Q_MAX[13]}}, Q_MAX})) q_sat = Q_MAX;",
            "      else if (value < $signed({{14{Q_MIN[13]}}, Q_MIN})) q_sat = Q_MIN;",
            "      else q_sat = value[13:0];",
            "    end",
            "  endfunction",
            "",
            "  function automatic q_t q_add(input q_t a, input q_t b);",
            "    q_add = q_sat(qwide_t'(a) + qwide_t'(b));",
            "  endfunction",
            "",
            "  function automatic q_t q_sub(input q_t a, input q_t b);",
            "    q_sub = q_sat(qwide_t'(a) - qwide_t'(b));",
            "  endfunction",
            "",
            "  function automatic q_t q_mul(input q_t a, input q_t b);",
            "    qwide_t product;",
            "    qwide_t rounded;",
            "    begin",
            "      product = $signed(a) * $signed(b);",
            "      if (product >= 0) q_mul = q_sat((product + 28'sd512) >>> FRAC_BITS);",
            "      else q_mul = q_sat(-(((-product) + 28'sd512) >>> FRAC_BITS));",
            "    end",
            "  endfunction",
            "",
            "  function automatic q_t q_relu(input q_t value);",
            "    q_relu = value[13] ? Q_ZERO : value;",
            "  endfunction",
            "",
            "  function automatic q_t q_relu_prime(input q_t value);",
            "    q_relu_prime = (value[13] || value == Q_ZERO) ? Q_ZERO : Q_ONE;",
            "  endfunction",
            "",
            "  function automatic q_t q_phi(input q_t value, input int act_kind);",
            "    if (act_kind == 1) q_phi = q_relu(value);",
            "    else q_phi = value;",
            "  endfunction",
            "",
            "  function automatic q_t q_phi_prime(input q_t value, input int act_kind);",
            "    if (act_kind == 1) q_phi_prime = q_relu_prime(value);",
            "    else q_phi_prime = Q_ONE;",
            "  endfunction",
            "endpackage",
            "",
            "`default_nettype wire",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def write_reference_role_rtl(
    path: Path,
    *,
    module: str,
    manifest: dict[str, object],
    learn_mode: str,
    frozen_params: bool,
) -> None:
    widths = [int(v) for v in manifest["widths"]]  # type: ignore[index]
    layers = len(widths)
    networks = int(manifest["networks"])
    max_width = max(widths)
    total_neurons = int(manifest["logical_neurons_total"])
    active_edges = int(manifest["active_edges_per_network"])
    pairs = manifest["layer_pairs"]
    assert isinstance(pairs, list)
    max_edges = max((int(pair["active_edges"]) for pair in pairs), default=1)  # type: ignore[index]
    act_kinds = [int(v) for v in manifest["act_kinds"]]  # type: ignore[index]
    final_flat_bits = networks * max_width * 14
    all_flat_bits = networks * layers * max_width * 14
    net_addr_w = clog2_width(networks)
    layer_addr_w = clog2_width(layers)
    idx_addr_w = clog2_width(max_width)
    pair_addr_w = clog2_width(max(layers - 1, 1))
    edge_addr_w = clog2_width(max_edges)
    can_learn_bias = "1'b1" if (not frozen_params and learn_mode in {"full", "bias-only"}) else "1'b0"
    can_learn_weight = "1'b1" if (not frozen_params and learn_mode == "full") else "1'b0"
    weight_ref = "INIT_WEIGHT_Q[net_idx][pair_idx][edge_idx]" if frozen_params else "weight_q[net_idx][pair_idx][edge_idx]"
    bias_ref = "INIT_BIAS_Q[net_idx][layer_idx][idx]" if frozen_params else "bias_q[net_idx][layer_idx][idx]"
    bias_reset = "            /* frozen params: bias uses INIT_BIAS_Q directly */" if frozen_params else "            bias_q[n][l][i] <= INIT_BIAS_Q[n][l][i];"
    weight_reset = "            /* frozen params: weight uses INIT_WEIGHT_Q directly */" if frozen_params else "            weight_q[n][lp][e] <= INIT_WEIGHT_Q[n][lp][e];"
    bias_update = "          /* frozen params: no bias update */" if frozen_params else "          bias_q[net_idx][layer_idx][idx] <= q_add(bias_q[net_idx][layer_idx][idx], mul_y);"
    weight_update = "          /* frozen params: no weight update */" if frozen_params else "          weight_q[net_idx][pair_idx][edge_idx] <= q_add(weight_q[net_idx][pair_idx][edge_idx], mul_y);"

    lines = [
        "`timescale 1ns/1ps",
        "`default_nettype none",
        "",
        f"`include \"{module}_pkg.sv\"",
        "",
        f"module {module} #(",
        "    parameter int ACT_KIND = 1",
        ") (",
        "    input  logic clk,",
        "    input  logic rst_n,",
        "    input  logic state_reset_i,",
        "    input  logic tick_i,",
        "    input  logic learn_enable_i,",
        "    input  logic signed [13:0] alpha_q_i,",
        "    input  logic signed [13:0] gamma_q_i,",
        "    input  logic load_x_i,",
        f"    input  logic [{net_addr_w - 1}:0] load_network_i,",
        f"    input  logic [{layer_addr_w - 1}:0] load_layer_i,",
        f"    input  logic [{idx_addr_w - 1}:0] load_index_i,",
        "    input  logic signed [13:0] load_value_q_i,",
        "    output logic tick_o,",
        f"    output logic signed [{final_flat_bits - 1}:0] final_x_flat_q_o,",
        f"    output logic signed [{all_flat_bits - 1}:0] all_x_flat_q_o,",
        "    output logic [31:0] active_edges_per_network_o,",
        "    output logic [31:0] logical_neurons_total_o",
        ");",
        f"  import {module}_pkg::*;",
        "",
        "  typedef enum logic [3:0] {",
        "    S_IDLE,",
        "    S_INIT,",
        "    S_PRED,",
        "    S_EPS,",
        "    S_BACK,",
        "    S_STATE_DERIV,",
        "    S_STATE_APPLY,",
        "    S_BIAS,",
        "    S_WUP_ALPHA,",
        "    S_WUP_APPLY,",
        "    S_DONE",
        "  } st_e;",
        "",
        "  st_e st;",
        f"  logic [{net_addr_w - 1}:0] net_idx;",
        f"  logic [{layer_addr_w - 1}:0] layer_idx;",
        f"  logic [{idx_addr_w - 1}:0] idx;",
        f"  logic [{pair_addr_w - 1}:0] pair_idx;",
        f"  logic [{edge_addr_w - 1}:0] edge_idx;",
        "  int lower_idx;",
        "  int upper_idx;",
        "  int upper_layer_idx;",
        "  q_t state_drive_q;",
        "  q_t learn_delta_q;",
        "",
        "  q_t x_state_q [NETWORKS][LAYERS][MAX_WIDTH];",
        "  q_t x_tick_q  [NETWORKS][LAYERS][MAX_WIDTH];",
        "  q_t eps_q     [NETWORKS][LAYERS][MAX_WIDTH];",
        "  q_t mu_q      [NETWORKS][LAYERS][MAX_WIDTH];",
        "  q_t back_q    [NETWORKS][LAYERS][MAX_WIDTH];",
        "",
        "  q_t mul_a;",
        "  q_t mul_b;",
        "  q_t mul_y;",
        "",
        f"  assign active_edges_per_network_o = 32'd{active_edges};",
        f"  assign logical_neurons_total_o = 32'd{total_neurons};",
        "",
        "  generate",
        "    for (genvar all_n = 0; all_n < NETWORKS; all_n++) begin : G_ALL_OUT_N",
        "      for (genvar all_l = 0; all_l < LAYERS; all_l++) begin : G_ALL_OUT_L",
        "        for (genvar all_i = 0; all_i < MAX_WIDTH; all_i++) begin : G_ALL_OUT_I",
        "          if (all_i < WIDTHS[all_l]) begin : G_ACTIVE_ALL_OUT",
        "            assign all_x_flat_q_o[((all_n*LAYERS*MAX_WIDTH + all_l*MAX_WIDTH + all_i)*14) +: 14] = x_state_q[all_n][all_l][all_i];",
        "          end else begin : G_UNUSED_ALL_OUT",
        "            assign all_x_flat_q_o[((all_n*LAYERS*MAX_WIDTH + all_l*MAX_WIDTH + all_i)*14) +: 14] = Q_ZERO;",
        "          end",
        "        end",
        "      end",
        "    end",
        "    for (genvar out_n = 0; out_n < NETWORKS; out_n++) begin : G_FINAL_OUT_N",
        "      for (genvar out_i = 0; out_i < MAX_WIDTH; out_i++) begin : G_FINAL_OUT_I",
        "        if (out_i < WIDTHS[LAYERS-1]) begin : G_ACTIVE_FINAL_OUT",
        "          assign final_x_flat_q_o[(out_n*MAX_WIDTH + out_i)*14 +: 14] = x_state_q[out_n][LAYERS-1][out_i];",
        "        end else begin : G_UNUSED_FINAL_OUT",
        "          assign final_x_flat_q_o[(out_n*MAX_WIDTH + out_i)*14 +: 14] = Q_ZERO;",
        "        end",
        "      end",
        "    end",
        "  endgenerate",
        "",
        "  always_comb begin",
        "    lower_idx = int'(EDGES[pair_idx][edge_idx].lower);",
        "    upper_idx = int'(EDGES[pair_idx][edge_idx].upper);",
        "    upper_layer_idx = int'(pair_idx) + 1;",
        "    mul_a = Q_ZERO;",
        "    mul_b = Q_ZERO;",
        "    unique case (st)",
        "      S_PRED: begin",
        f"        mul_a = {weight_ref};",
        "        mul_b = q_phi(x_tick_q[net_idx][pair_idx][lower_idx], ACT_KINDS[pair_idx]);",
        "      end",
        "      S_BACK: begin",
        f"        mul_a = {weight_ref};",
        "        mul_b = eps_q[net_idx][upper_layer_idx][upper_idx];",
        "      end",
        "      S_STATE_DERIV: begin",
        "        mul_a = q_phi_prime(x_tick_q[net_idx][layer_idx][idx], ACT_KINDS[layer_idx]);",
        "        mul_b = back_q[net_idx][layer_idx][idx];",
        "      end",
        "      S_STATE_APPLY: begin",
        "        mul_a = gamma_q_i;",
        "        mul_b = state_drive_q;",
        "      end",
        "      S_BIAS: begin",
        "        mul_a = alpha_q_i;",
        "        mul_b = eps_q[net_idx][layer_idx][idx];",
        "      end",
        "      S_WUP_ALPHA: begin",
        "        mul_a = alpha_q_i;",
        "        mul_b = eps_q[net_idx][upper_layer_idx][upper_idx];",
        "      end",
        "      S_WUP_APPLY: begin",
        "        mul_a = learn_delta_q;",
        "        mul_b = q_phi(x_tick_q[net_idx][pair_idx][lower_idx], ACT_KINDS[pair_idx]);",
        "      end",
        "      default: begin",
        "        mul_a = Q_ZERO;",
        "        mul_b = Q_ZERO;",
        "      end",
        "    endcase",
        "  end",
        "  assign mul_y = q_mul(mul_a, mul_b);",
        "",
        "  task automatic advance_neuron(input st_e next_state);",
        "    begin",
        "      if (int'(idx) + 1 < WIDTHS[layer_idx]) begin",
        "        idx <= idx + 1'b1;",
        "      end else begin",
        "        idx <= '0;",
        "        if (int'(layer_idx) + 1 < LAYERS) begin",
        "          layer_idx <= layer_idx + 1'b1;",
        "        end else begin",
        "          layer_idx <= '0;",
        "          if (int'(net_idx) + 1 < NETWORKS) begin",
        "            net_idx <= net_idx + 1'b1;",
        "          end else begin",
        "            net_idx <= '0;",
        "            st <= next_state;",
        "          end",
        "        end",
        "      end",
        "    end",
        "  endtask",
        "",
        "  task automatic advance_edge(input st_e next_state);",
        "    begin",
        "      if (int'(edge_idx) + 1 < EDGE_COUNTS[pair_idx]) begin",
        "        edge_idx <= edge_idx + 1'b1;",
        "      end else begin",
        "        edge_idx <= '0;",
        "        if (int'(pair_idx) + 1 < LAYERS - 1) begin",
        "          pair_idx <= pair_idx + 1'b1;",
        "        end else begin",
        "          pair_idx <= '0;",
        "          if (int'(net_idx) + 1 < NETWORKS) begin",
        "            net_idx <= net_idx + 1'b1;",
        "          end else begin",
        "            net_idx <= '0;",
        "            st <= next_state;",
        "          end",
        "        end",
        "      end",
        "    end",
        "  endtask",
        "",
        "  always_ff @(posedge clk) begin",
        "    if (!rst_n || state_reset_i) begin",
        "      st <= S_IDLE;",
        "      tick_o <= 1'b0;",
        "      net_idx <= '0;",
        "      layer_idx <= '0;",
        "      idx <= '0;",
        "      pair_idx <= '0;",
        "      edge_idx <= '0;",
        "      state_drive_q <= Q_ZERO;",
        "      learn_delta_q <= Q_ZERO;",
        "      for (int n = 0; n < NETWORKS; n++) begin",
        "        for (int l = 0; l < LAYERS; l++) begin",
        "          for (int i = 0; i < MAX_WIDTH; i++) begin",
        "            x_state_q[n][l][i] <= Q_ZERO;",
        "            x_tick_q[n][l][i] <= Q_ZERO;",
        "            eps_q[n][l][i] <= Q_ZERO;",
        bias_reset,
        "            mu_q[n][l][i] <= Q_ZERO;",
        "            back_q[n][l][i] <= Q_ZERO;",
        "          end",
        "        end",
        "        for (int lp = 0; lp < LAYERS - 1; lp++) begin",
        "          for (int e = 0; e < MAX_EDGES; e++) begin",
        weight_reset,
        "          end",
        "        end",
        "      end",
        "    end else begin",
        "      tick_o <= 1'b0;",
        "      if (load_x_i && st == S_IDLE &&",
        "          (int'(load_network_i) < NETWORKS) &&",
        "          (int'(load_layer_i) < LAYERS) &&",
        "          (int'(load_index_i) < WIDTHS[load_layer_i])) begin",
        "        x_state_q[load_network_i][load_layer_i][load_index_i] <= load_value_q_i;",
        "      end",
        "",
        "      unique case (st)",
        "        S_IDLE: begin",
        "          if (tick_i) begin",
        "            net_idx <= '0;",
        "            layer_idx <= '0;",
        "            idx <= '0;",
        "            pair_idx <= '0;",
        "            edge_idx <= '0;",
        "            st <= S_INIT;",
        "          end",
        "        end",
        "",
        "        S_INIT: begin",
        "          x_tick_q[net_idx][layer_idx][idx] <= x_state_q[net_idx][layer_idx][idx];",
        f"          mu_q[net_idx][layer_idx][idx] <= {bias_ref};",
        "          back_q[net_idx][layer_idx][idx] <= Q_ZERO;",
        "          advance_neuron(S_PRED);",
        "        end",
        "",
        "        S_PRED: begin",
        "          mu_q[net_idx][upper_layer_idx][upper_idx] <= q_add(mu_q[net_idx][upper_layer_idx][upper_idx], mul_y);",
        "          advance_edge(S_EPS);",
        "        end",
        "",
        "        S_EPS: begin",
        "          eps_q[net_idx][layer_idx][idx] <= q_sub(x_tick_q[net_idx][layer_idx][idx], mu_q[net_idx][layer_idx][idx]);",
        "          advance_neuron(S_BACK);",
        "        end",
        "",
        "        S_BACK: begin",
        "          back_q[net_idx][pair_idx][lower_idx] <= q_add(back_q[net_idx][pair_idx][lower_idx], mul_y);",
        "          advance_edge(S_STATE_DERIV);",
        "        end",
        "",
        "        S_STATE_DERIV: begin",
        "          state_drive_q <= q_sub(mul_y, eps_q[net_idx][layer_idx][idx]);",
        "          st <= S_STATE_APPLY;",
        "        end",
        "",
        "        S_STATE_APPLY: begin",
        "          x_state_q[net_idx][layer_idx][idx] <= q_add(x_tick_q[net_idx][layer_idx][idx], mul_y);",
        "          st <= S_STATE_DERIV;",
        f"          advance_neuron((learn_enable_i && {can_learn_bias}) ? S_BIAS : S_DONE);",
        "        end",
        "",
        "        S_BIAS: begin",
        bias_update,
        f"          advance_neuron({can_learn_weight} ? S_WUP_ALPHA : S_DONE);",
        "        end",
        "",
        "        S_WUP_ALPHA: begin",
        "          learn_delta_q <= mul_y;",
        "          st <= S_WUP_APPLY;",
        "        end",
        "",
        "        S_WUP_APPLY: begin",
        weight_update,
        "          st <= S_WUP_ALPHA;",
        "          advance_edge(S_DONE);",
        "        end",
        "",
        "        S_DONE: begin",
        "          tick_o <= 1'b1;",
        "          st <= S_IDLE;",
        "        end",
        "",
        "        default: st <= S_IDLE;",
        "      endcase",
        "    end",
        "  end",
        "endmodule",
        "",
        "`default_nettype wire",
    ]
    if not frozen_params:
        insert_at = lines.index("  q_t mu_q      [NETWORKS][LAYERS][MAX_WIDTH];")
        lines[insert_at:insert_at] = [
            "  q_t weight_q  [NETWORKS][LAYERS-1][MAX_EDGES];",
            "  q_t bias_q    [NETWORKS][LAYERS][MAX_WIDTH];",
        ]
    path.write_text("\n".join(lines) + "\n", encoding="ascii")




def write_local_core_role_rtl(
    path: Path,
    *,
    module: str,
    pkg_module: str,
    manifest: dict[str, object],
    learn_mode: str,
    frozen_params: bool,
) -> None:
    widths = [int(v) for v in manifest["widths"]]  # type: ignore[index]
    layers = len(widths)
    networks = int(manifest["networks"])
    max_width = max(widths)
    total_neurons = int(manifest["logical_neurons_total"])
    active_edges = int(manifest["active_edges_per_network"])
    pairs = manifest["layer_pairs"]
    assert isinstance(pairs, list)
    max_edges = max((int(pair["active_edges"]) for pair in pairs), default=1)  # type: ignore[index]
    act_kinds = [int(v) for v in manifest["act_kinds"]]  # type: ignore[index]
    net_addr_w = clog2_width(networks)
    layer_addr_w = clog2_width(layers)
    idx_addr_w = clog2_width(max_width)
    final_flat_bits = networks * max_width * 14
    all_flat_bits = networks * layers * max_width * 14
    role_latency = 4 * total_neurons + 2 * active_edges + 1
    latency_w = clog2_width(role_latency + 1)
    core_module = sv_ident(f"{module}_neuron_core")
    synapse_module = sv_ident(f"{module}_synapse_core")

    wire_lines: list[str] = []
    inst_lines: list[str] = []
    output_lines: list[str] = []
    mu_init_lines: list[str] = []
    pred_lines: list[str] = []
    back_lines: list[str] = []
    param_lines: list[str] = []
    param_reset_lines: list[str] = []
    param_update_lines: list[str] = []
    debug_lines: list[str] = []
    can_learn_bias = (not frozen_params) and learn_mode in {"full", "bias-only"}
    can_learn_weight = (not frozen_params) and learn_mode == "full"
    synapse_wrapper_lines: list[str] = []
    neuron_wrapper_lines: list[str] = []
    for act_kind in sorted(set(act_kinds)):
        synapse_wrapper = sv_ident(f"{synapse_module}_act{act_kind}")
        synapse_wrapper_lines.extend(
            [
                "(* keep_hierarchy *)",
                f"module {synapse_wrapper} (",
                "    input logic clk, input logic rst_n, input logic state_reset_i, input logic update_i,",
                "    input logic signed [13:0] alpha_q_i, input logic signed [13:0] init_weight_q_i,",
                "    input logic signed [13:0] lower_x_q_i, input logic signed [13:0] upper_eps_q_i,",
                "    output logic signed [13:0] weight_q_o, output logic signed [13:0] pred_q_o,",
                "    output logic signed [13:0] back_q_o",
                ");",
                f"  {synapse_module} #(.ACT_KIND_LOCAL({act_kind})) u_core (.*);",
                "endmodule",
                "",
            ]
        )
        neuron_wrapper = sv_ident(f"{core_module}_act{act_kind}")
        neuron_wrapper_lines.extend(
            [
                "(* keep_hierarchy *)",
                f"module {neuron_wrapper} (",
                "    input logic clk, input logic rst_n, input logic state_reset_i, input logic load_i,",
                "    input logic signed [13:0] load_value_q_i, input logic update_i,",
                "    input logic signed [13:0] gamma_q_i, input logic signed [13:0] mu_q_i,",
                "    input logic signed [13:0] back_q_i, output logic signed [13:0] x_q_o,",
                "    output logic signed [13:0] eps_q_o, output logic signed [13:0] eps_state_q_o",
                ");",
                f"  {core_module} #(.ACT_KIND_LOCAL({act_kind})) u_core (.*);",
                "endmodule",
                "",
            ]
        )
    for n in range(networks):
        for l, width in enumerate(widths):
            for i in range(max_width):
                x_name = sv_ident(f"x_n{n}_l{l}_i{i}")
                eps_name = sv_ident(f"eps_n{n}_l{l}_i{i}")
                eps_state_name = sv_ident(f"eps_state_n{n}_l{l}_i{i}")
                mu_name = sv_ident(f"mu_n{n}_l{l}_i{i}")
                back_name = sv_ident(f"back_n{n}_l{l}_i{i}")
                wire_lines.extend([f"  q_t {x_name};", f"  q_t {eps_name};", f"  q_t {eps_state_name};", f"  q_t {mu_name};", f"  q_t {back_name};"])
                dst = (n * layers * max_width + l * max_width + i) * 14
                final_dst = (n * max_width + i) * 14
                if i < width:
                    neuron_macro = sv_ident(f"{core_module}_act{act_kinds[l]}")
                    inst_lines.extend(
                        [
                            f"  {neuron_macro} u_core_n{n}_l{l}_i{i} (",
                            "    .clk(clk),",
                            "    .rst_n(rst_n),",
                            "    .state_reset_i(state_reset_i),",
                            f"    .load_i(load_x_i && st == S_IDLE && load_network_i == {net_addr_w}'d{n} && load_layer_i == {layer_addr_w}'d{l} && load_index_i == {idx_addr_w}'d{i}),",
                            "    .load_value_q_i(load_value_q_i),",
                            "    .update_i(update_cores),",
                            "    .gamma_q_i(gamma_q_i),",
                            f"    .mu_q_i({mu_name}),",
                            f"    .back_q_i({back_name}),",
                            f"    .x_q_o({x_name}),",
                            f"    .eps_q_o({eps_name}),",
                            f"    .eps_state_q_o({eps_state_name})",
                            "  );",
                            "",
                        ]
                    )
                    output_lines.append(f"  assign all_x_flat_q_o[{dst} +: 14] = {x_name};")
                    if l == layers - 1:
                        output_lines.append(f"  assign final_x_flat_q_o[{final_dst} +: 14] = {x_name};")
                    elif l == 0:
                        pass
                else:
                    output_lines.append(f"  assign all_x_flat_q_o[{dst} +: 14] = Q_ZERO;")
                    if l == layers - 1:
                        output_lines.append(f"  assign final_x_flat_q_o[{final_dst} +: 14] = Q_ZERO;")
                if i < width:
                    bias_name = sv_ident(f"bias_n{n}_l{l}_i{i}")
                    param_lines.append(f"  q_t {bias_name};")
                    param_reset_lines.append(f"      {bias_name} <= INIT_BIAS_Q[{n}][{l}][{i}];")
                    if can_learn_bias:
                        param_update_lines.append(f"      if (learn_enable_i && update_cores) {bias_name} <= q_add({bias_name}, q_mul(alpha_q_i, {eps_name}));")
                    mu_init_lines.append(f"    {mu_name} = {bias_name};")
                else:
                    mu_init_lines.append(f"    {mu_name} = {'INIT_BIAS_Q[%d][%d][%d]' % (n, l, i) if i < width else 'Q_ZERO'};")
                mu_init_lines.append(f"    {back_name} = Q_ZERO;")
                debug_lines.append(f"  assign x_state_q[{n}][{l}][{i}] = {x_name if i < width else 'Q_ZERO'};")
                debug_lines.append(f"  assign eps_q[{n}][{l}][{i}] = {eps_state_name if i < width else 'Q_ZERO'};")
                if i < width:
                    debug_lines.append(f"  assign bias_q[{n}][{l}][{i}] = {bias_name};")
                else:
                    debug_lines.append(f"  assign bias_q[{n}][{l}][{i}] = {'INIT_BIAS_Q[%d][%d][%d]' % (n, l, i) if i < width else 'Q_ZERO'};")
    for n in range(networks):
        for pair_idx, pair in enumerate(pairs):
            assert isinstance(pair, dict)
            edges = pair["edges"]
            assert isinstance(edges, list)
            for edge_idx, edge in enumerate(edges):
                assert isinstance(edge, dict)
                lower = int(edge["lower"])
                upper = int(edge["upper"])
                lower_x = sv_ident(f"x_n{n}_l{pair_idx}_i{lower}")
                upper_mu = sv_ident(f"mu_n{n}_l{pair_idx + 1}_i{upper}")
                upper_eps = sv_ident(f"eps_n{n}_l{pair_idx + 1}_i{upper}")
                lower_back = sv_ident(f"back_n{n}_l{pair_idx}_i{lower}")
                weight_ref = sv_ident(f"weight_n{n}_p{pair_idx}_e{edge_idx}")
                pred_contrib = sv_ident(f"pred_n{n}_p{pair_idx}_e{edge_idx}")
                back_contrib = sv_ident(f"edge_back_n{n}_p{pair_idx}_e{edge_idx}")
                synapse_macro = sv_ident(f"{synapse_module}_act{act_kinds[pair_idx]}")
                wire_lines.extend([f"  q_t {weight_ref};", f"  q_t {pred_contrib};", f"  q_t {back_contrib};"])
                inst_lines.extend(
                    [
                        f"  {synapse_macro} u_synapse_n{n}_p{pair_idx}_e{edge_idx} (",
                        "    .clk(clk),",
                        "    .rst_n(rst_n),",
                        "    .state_reset_i(state_reset_i),",
                        f"    .update_i(learn_enable_i && update_cores && 1'b{int(can_learn_weight)}),",
                        "    .alpha_q_i(alpha_q_i),",
                        f"    .init_weight_q_i(INIT_WEIGHT_Q[{n}][{pair_idx}][{edge_idx}]),",
                        f"    .lower_x_q_i({lower_x}),",
                        f"    .upper_eps_q_i({upper_eps}),",
                        f"    .weight_q_o({weight_ref}),",
                        f"    .pred_q_o({pred_contrib}),",
                        f"    .back_q_o({back_contrib})",
                        "  );",
                        "",
                    ]
                )
                pred_lines.append(f"    {upper_mu} = q_add({upper_mu}, {pred_contrib});")
                back_lines.append(f"    {lower_back} = q_add({lower_back}, {back_contrib});")
                debug_lines.append(f"  assign weight_q[{n}][{pair_idx}][{edge_idx}] = {weight_ref};")
    for n in range(networks):
        for pair_idx, pair in enumerate(pairs):
            assert isinstance(pair, dict)
            for edge_idx in range(int(pair["active_edges"]), max_edges):  # type: ignore[index]
                debug_lines.append(f"  assign weight_q[{n}][{pair_idx}][{edge_idx}] = Q_ZERO;")
    for n in range(networks):
        for i in range(widths[-1], max_width):
            final_dst = (n * max_width + i) * 14
            if f"  assign final_x_flat_q_o[{final_dst} +: 14] = Q_ZERO;" not in output_lines:
                output_lines.append(f"  assign final_x_flat_q_o[{final_dst} +: 14] = Q_ZERO;")

    lines = [
        "`timescale 1ns/1ps",
        "`default_nettype none",
        "",
        "(* keep_hierarchy *)",
        f"module {synapse_module} #(",
        "    parameter int ACT_KIND_LOCAL = 1",
        ") (",
        "    input  logic clk,",
        "    input  logic rst_n,",
        "    input  logic state_reset_i,",
        "    input  logic update_i,",
        "    input  logic signed [13:0] alpha_q_i,",
        "    input  logic signed [13:0] init_weight_q_i,",
        "    input  logic signed [13:0] lower_x_q_i,",
        "    input  logic signed [13:0] upper_eps_q_i,",
        "    output logic signed [13:0] weight_q_o,",
        "    output logic signed [13:0] pred_q_o,",
        "    output logic signed [13:0] back_q_o",
        ");",
        f"  import {pkg_module}_pkg::*;",
        "  q_t weight_q;",
        "  q_t activated_q;",
        "  q_t delta_q;",
        "  assign activated_q = q_phi(lower_x_q_i, ACT_KIND_LOCAL);",
        "  assign pred_q_o = q_mul(weight_q, activated_q);",
        "  assign back_q_o = q_mul(weight_q, upper_eps_q_i);",
        "  assign delta_q = q_mul(q_mul(alpha_q_i, upper_eps_q_i), activated_q);",
        "  assign weight_q_o = weight_q;",
        "  always_ff @(posedge clk) begin",
        "    if (!rst_n || state_reset_i) weight_q <= init_weight_q_i;",
        "    else if (update_i) weight_q <= q_add(weight_q, delta_q);",
        "  end",
        "endmodule",
        "",
        *synapse_wrapper_lines,
        "(* keep_hierarchy *)",
        f"module {core_module} #(",
        "    parameter int ACT_KIND_LOCAL = 1",
        ") (",
        "    input  logic clk,",
        "    input  logic rst_n,",
        "    input  logic state_reset_i,",
        "    input  logic load_i,",
        "    input  logic signed [13:0] load_value_q_i,",
        "    input  logic update_i,",
        "    input  logic signed [13:0] gamma_q_i,",
        "    input  logic signed [13:0] mu_q_i,",
        "    input  logic signed [13:0] back_q_i,",
        "    output logic signed [13:0] x_q_o,",
        "    output logic signed [13:0] eps_q_o,",
        "    output logic signed [13:0] eps_state_q_o",
        ");",
        f"  import {pkg_module}_pkg::*;",
        "  q_t x_q;",
        "  q_t eps_q;",
        "  q_t eps_next_q;",
        "  q_t state_drive_q;",
        "  q_t x_next_q;",
        "  assign eps_next_q = q_sub(x_q, mu_q_i);",
        "  assign state_drive_q = q_sub(q_mul(q_phi_prime(x_q, ACT_KIND_LOCAL), back_q_i), eps_next_q);",
        "  assign x_next_q = q_add(x_q, q_mul(gamma_q_i, state_drive_q));",
        "  assign x_q_o = x_q;",
        "  assign eps_q_o = eps_next_q;",
        "  assign eps_state_q_o = eps_q;",
        "  always_ff @(posedge clk) begin",
        "    if (!rst_n || state_reset_i) begin",
        "      x_q <= Q_ZERO;",
        "      eps_q <= Q_ZERO;",
        "    end else begin",
        "      if (load_i) x_q <= load_value_q_i;",
        "      else if (update_i) x_q <= x_next_q;",
        "      if (update_i) eps_q <= eps_next_q;",
        "    end",
        "  end",
        "endmodule",
        "",
        *neuron_wrapper_lines,
        f"module {module} #(",
        "    parameter int ACT_KIND = 1",
        ") (",
        "    input  logic clk,",
        "    input  logic rst_n,",
        "    input  logic state_reset_i,",
        "    input  logic tick_i,",
        "    input  logic learn_enable_i,",
        "    input  logic signed [13:0] alpha_q_i,",
        "    input  logic signed [13:0] gamma_q_i,",
        "    input  logic load_x_i,",
        f"    input  logic [{net_addr_w - 1}:0] load_network_i,",
        f"    input  logic [{layer_addr_w - 1}:0] load_layer_i,",
        f"    input  logic [{idx_addr_w - 1}:0] load_index_i,",
        "    input  logic signed [13:0] load_value_q_i,",
        "    output logic tick_o,",
        f"    output logic signed [{final_flat_bits - 1}:0] final_x_flat_q_o,",
        f"    output logic signed [{all_flat_bits - 1}:0] all_x_flat_q_o,",
        "    output logic [31:0] active_edges_per_network_o,",
        "    output logic [31:0] logical_neurons_total_o",
        ");",
        f"  import {pkg_module}_pkg::*;",
        "  typedef enum logic [1:0] {S_IDLE, S_BUSY} st_e;",
        "  st_e st;",
        f"  logic [{latency_w - 1}:0] wait_count;",
        "  logic update_cores;",
        "  q_t x_state_q [NETWORKS][LAYERS][MAX_WIDTH];",
        "  q_t eps_q     [NETWORKS][LAYERS][MAX_WIDTH];",
        "  q_t bias_q    [NETWORKS][LAYERS][MAX_WIDTH];",
        "  q_t weight_q  [NETWORKS][LAYERS-1][MAX_EDGES];",
        *param_lines,
        f"  assign active_edges_per_network_o = 32'd{active_edges};",
        f"  assign logical_neurons_total_o = 32'd{total_neurons};",
        "  assign update_cores = (st == S_IDLE) && tick_i;",
        "  always_comb begin",
        *mu_init_lines,
        "",
        *pred_lines,
        "",
        *back_lines,
        "  end",
        "",
        *wire_lines,
        "",
        *debug_lines,
        "",
        *inst_lines,
        *output_lines,
        "",
        "  always_ff @(posedge clk) begin",
        "    if (!rst_n || state_reset_i) begin",
        "      st <= S_IDLE;",
        "      tick_o <= 1'b0;",
        "      wait_count <= '0;",
        *param_reset_lines,
        "    end else begin",
        "      tick_o <= 1'b0;",
        *param_update_lines,
        "      unique case (st)",
        "        S_IDLE: begin",
        "          if (tick_i) begin",
        f"            wait_count <= {latency_w}'d{role_latency};",
        "            st <= S_BUSY;",
        "          end",
        "        end",
        "        S_BUSY: begin",
        "          if (wait_count <= 1) begin",
        "            tick_o <= 1'b1;",
        "            wait_count <= '0;",
        "            st <= S_IDLE;",
        "          end else begin",
        "            wait_count <= wait_count - 1'b1;",
        "          end",
        "        end",
        "        default: st <= S_IDLE;",
        "      endcase",
        "    end",
        "  end",
        "endmodule",
        "",
        "`default_nettype wire",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def artifact_keys(path: Path) -> set[str]:
    import numpy as np

    data = np.load(path, allow_pickle=False)
    return set(data.files)


def artifact_meta(path: Path) -> dict[str, object]:
    import numpy as np

    data = np.load(path, allow_pickle=False)
    return json.loads(str(data["meta_json"]))


def artifact_engine_kernels(meta: dict[str, object]) -> list[str]:
    roles = meta.get("roles")
    if isinstance(roles, dict):
        kernels = [kernel for kernel in ENGINE_KERNELS if kernel in roles]
        if kernels:
            missing = [kernel for kernel in ENGINE_KERNELS if kernel not in kernels]
            if missing:
                raise ValueError(f"artifact roles missing engine kernels: {', '.join(missing)}")
            return kernels
    return ENGINE_KERNELS


def physical_fixed_roles(meta: dict[str, object], setting: str) -> set[str]:
    normalized = setting.strip().lower()
    if normalized in {"", "none"}:
        return set()
    if normalized == "auto":
        online = meta.get("online_learning")
        if isinstance(online, dict) and online.get("fixed_g") is True:
            roles = {"value"}
            if online.get("policy_adaptation") == "frozen":
                roles.add("policy")
            return roles
        return set()
    return {role.strip() for role in normalized.split(",") if role.strip()}

"""
A topology manifest is a hardware recipe for one PC network/role:
.npz artifact -> manifest JSON

tells RTL generation:
how many layers
how many neurons per layer
which actiation each layer uses
which local-neighbor edges exist
what each edge weight is
what each bias is
which roles are fixed/plastic
"""

def write_role_compare_tb(
    path: Path,
    *,
    ref_module: str,
    dut_module: str,
    tb_module: str,
    manifest: dict[str, object],
    ticks: int,
) -> None:
    widths = [int(v) for v in manifest["widths"]]  # type: ignore[index]
    networks = int(manifest["networks"])
    max_width = max(widths)
    net_addr_w = clog2_width(networks)
    layer_addr_w = clog2_width(len(widths))
    idx_addr_w = clog2_width(max_width)
    final_bits = networks * max_width * 14
    all_bits = networks * len(widths) * max_width * 14
    active_edges = int(manifest["active_edges_per_network"])
    total_neurons = int(manifest["logical_neurons_total"])
    default_init = [
        q_from_float(1.0),
        q_from_float(-0.5),
        q_from_float(0.25),
        q_from_float(0.0),
        q_from_float(0.75),
        q_from_float(-1.0),
        q_from_float(0.125),
        q_from_float(0.5),
    ][: widths[0]]
    lines = [
        "`timescale 1ns/1ps",
        "`default_nettype none",
        "",
        f"module {tb_module};",
        "  logic clk = 1'b0;",
        "  logic rst_n = 1'b0;",
        "  logic state_reset_i = 1'b0;",
        "  logic tick_i = 1'b0;",
        "  logic learn_enable_i = 1'b0;",
        "  logic signed [13:0] alpha_q_i = 14'sd102;",
        "  logic signed [13:0] gamma_q_i = 14'sd102;",
        "  logic load_x_i = 1'b0;",
        f"  logic [{net_addr_w - 1}:0] load_network_i = '0;",
        f"  logic [{layer_addr_w - 1}:0] load_layer_i = '0;",
        f"  logic [{idx_addr_w - 1}:0] load_index_i = '0;",
        "  logic signed [13:0] load_value_q_i = 14'sd0;",
        "  logic ref_tick_o;",
        "  logic dut_tick_o;",
        f"  logic signed [{final_bits - 1}:0] ref_final_x_flat_q_o;",
        f"  logic signed [{final_bits - 1}:0] dut_final_x_flat_q_o;",
        f"  logic signed [{all_bits - 1}:0] ref_all_x_flat_q_o;",
        f"  logic signed [{all_bits - 1}:0] dut_all_x_flat_q_o;",
        "  logic [31:0] ref_active_edges_per_network_o;",
        "  logic [31:0] dut_active_edges_per_network_o;",
        "  logic [31:0] ref_logical_neurons_total_o;",
        "  logic [31:0] dut_logical_neurons_total_o;",
        "",
        "  always #5 clk = ~clk;",
        "",
    ]
    for instance, module, prefix in [("ref_inst", ref_module, "ref"), ("dut_inst", dut_module, "dut")]:
        lines.extend(
            [
                f"  {module} {instance} (",
                "    .clk(clk),",
                "    .rst_n(rst_n),",
                "    .state_reset_i(state_reset_i),",
                "    .tick_i(tick_i),",
                "    .learn_enable_i(learn_enable_i),",
                "    .alpha_q_i(alpha_q_i),",
                "    .gamma_q_i(gamma_q_i),",
                "    .load_x_i(load_x_i),",
                "    .load_network_i(load_network_i),",
                "    .load_layer_i(load_layer_i),",
                "    .load_index_i(load_index_i),",
                "    .load_value_q_i(load_value_q_i),",
                f"    .tick_o({prefix}_tick_o),",
                f"    .final_x_flat_q_o({prefix}_final_x_flat_q_o),",
                f"    .all_x_flat_q_o({prefix}_all_x_flat_q_o),",
                f"    .active_edges_per_network_o({prefix}_active_edges_per_network_o),",
                f"    .logical_neurons_total_o({prefix}_logical_neurons_total_o)",
                "  );",
                "",
            ]
        )
    lines.extend(
        [
            f"  task automatic load_x(input logic [{layer_addr_w - 1}:0] layer, input logic [{idx_addr_w - 1}:0] idx, input logic signed [13:0] value);",
            "    begin",
            "      @(negedge clk);",
            "      load_network_i = '0;",
            "      load_layer_i = layer;",
            "      load_index_i = idx;",
            "      load_value_q_i = value;",
            "      load_x_i = 1'b1;",
            "      @(posedge clk);",
            "      @(negedge clk);",
            "      load_x_i = 1'b0;",
            "    end",
            "  endtask",
            "",
            "  task automatic do_tick(input int tick_no);",
            "    begin",
            "      @(negedge clk);",
            "      tick_i = 1'b1;",
            "      @(posedge clk);",
            "      @(negedge clk);",
            "      tick_i = 1'b0;",
            "      for (int wait_cycle = 0; wait_cycle < 100000; wait_cycle++) begin",
            "        @(posedge clk);",
            "        if (ref_tick_o || dut_tick_o) begin",
            "          if (!(ref_tick_o && dut_tick_o)) $fatal(1, \"tick mismatch on tick %0d\", tick_no);",
            "          @(negedge clk);",
            "          #1;",
            "          if (ref_final_x_flat_q_o !== dut_final_x_flat_q_o) $fatal(1, \"final output mismatch on tick %0d\", tick_no);",
            "          if (ref_all_x_flat_q_o !== dut_all_x_flat_q_o) $fatal(1, \"all-state output mismatch on tick %0d\", tick_no);",
            "          return;",
            "        end",
            "      end",
            "      $fatal(1, \"timeout waiting for tick_o on tick %0d\", tick_no);",
            "    end",
            "  endtask",
            "",
            "  initial begin",
            "    repeat (2) @(posedge clk);",
            "    rst_n = 1'b1;",
            "    repeat (1) @(posedge clk);",
            f"    if (ref_active_edges_per_network_o !== 32'd{active_edges}) $fatal(1, \"ref edge count mismatch\");",
            f"    if (dut_active_edges_per_network_o !== 32'd{active_edges}) $fatal(1, \"dut edge count mismatch\");",
            f"    if (ref_logical_neurons_total_o !== 32'd{total_neurons}) $fatal(1, \"ref neuron count mismatch\");",
            f"    if (dut_logical_neurons_total_o !== 32'd{total_neurons}) $fatal(1, \"dut neuron count mismatch\");",
        ]
    )
    for idx, value in enumerate(default_init):
        lines.append(f"    load_x({layer_addr_w}'d0, {idx_addr_w}'d{idx}, {sv_q(value)});")
    for tick_idx in range(ticks):
        lines.append(f"    do_tick({tick_idx + 1});")
    lines.extend(
        [
            f"    $display(\"PASS {tb_module}\");",
            "    $finish;",
            "  end",
            "endmodule",
            "",
            "`default_nettype wire",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def kernel_widths(kernel: str, hidden: int, meta: dict[str, object] | None = None) -> list[int]:
    if meta is not None:
        roles = meta.get("roles")
        if isinstance(roles, dict):
            spec = roles.get(kernel)
            if isinstance(spec, dict) and "widths" in spec:
                widths = [int(v) for v in spec["widths"]]  # type: ignore[index]
                if len(widths) < 2 or any(width <= 0 for width in widths):
                    raise ValueError(f"invalid artifact widths for {kernel}: {widths}")
                return widths
    if kernel in {"value", "policy"}:
        return [2, hidden, 4]
    if kernel in {"transition", "encoder", "decoder"}:
        top_dim = 6 if kernel == "transition" else 4
        return [4, hidden, top_dim]
    raise ValueError(f"unsupported engine kernel: {kernel}")


def q_bus_bits(width: int) -> int:
    return max(width, 1) * 14


def q_bus_decl(width: int) -> str:
    return f"[{q_bus_bits(width) - 1}:0]"

"""
Creates the five-role inference engine RTL wrapper
Writes a SystemVerilog file that instantiates:
encoder, transition, decoder, policy, and value networks
"""
def write_engine_top(path: Path, *, module: str, blocks: list[tuple[str, str, dict[str, object]]]) -> None:
    total_neurons = sum(int(block[2]["logical_neurons_total"]) for block in blocks)
    total_edges = sum(int(block[2]["active_edges_per_network"]) * int(block[2]["networks"]) for block in blocks)
    role_meta = {}
    for role, _block_module, manifest in blocks:
        widths = [int(v) for v in manifest["widths"]]  # type: ignore[index]
        role_meta[role] = {
            "widths": widths,
            "layers": len(widths),
            "bottom": widths[0],
            "top": widths[-1],
            "max_width": max(widths),
            "networks": int(manifest["networks"]),
            "output_activation": str(manifest.get("output_activation", "linear")),
        }
    required = {"encoder", "transition", "decoder", "policy", "value"}
    missing_roles = sorted(required - set(role_meta))
    if missing_roles:
        raise ValueError(f"engine requires roles: {', '.join(missing_roles)}")
    encoder = role_meta["encoder"]
    transition = role_meta["transition"]
    decoder = role_meta["decoder"]
    policy = role_meta["policy"]
    value = role_meta["value"]
    obs_load_count = max(int(encoder["bottom"]), int(transition["bottom"]))
    latent_load_count = int(encoder["top"])
    load_count = max(obs_load_count, latent_load_count)
    load_idx_w = clog2_width(load_count)
    obs_bits = q_bus_decl(obs_load_count)
    latent_bits = q_bus_decl(latent_load_count)
    action_bits = q_bus_decl(int(policy["top"]))
    value_bits = q_bus_decl(int(value["top"]) * int(value["networks"]))
    decoder_bits = q_bus_decl(int(decoder["top"]))
    transition_bits = q_bus_decl(int(transition["top"]))

    lines = [
        "`timescale 1ns/1ps",
        "`default_nettype none",
        "",
        f"module {module} (",
        "    input  logic clk,",
        "    input  logic rst_n,",
        "    input  logic state_reset_i,",
        "    input  logic tick_i,",
        "    input  logic learn_enable_i,",
        "    input  logic signed [13:0] alpha_q_i,",
        "    input  logic signed [13:0] gamma_q_i,",
        f"    input  logic signed {obs_bits} observation_q_i,",
        f"    input  logic signed {obs_bits} transition_context_q_i,",
        "    output logic tick_o,",
        f"    output logic signed {action_bits} action_q_o,",
        f"    output logic signed {value_bits} value_q_o,",
        f"    output logic signed {latent_bits} latent_state_q_o,",
        f"    output logic signed {decoder_bits} decoder_recon_q_o,",
        f"    output logic signed {transition_bits} transition_prediction_q_o,",
        "    output logic [31:0] active_edges_per_engine_o,",
        "    output logic [31:0] logical_neurons_total_o",
        ");",
        "",
    ]
    if policy["output_activation"] == "tanh":
        tanh_values = [
            int(np.clip(np.rint(np.tanh(index / 1024.0) * 1024.0), 0, 1024))
            for index in range(4097)
        ]
        lines.extend(
            [
                "  function automatic logic signed [13:0] q_tanh(input logic signed [13:0] value);",
                "    integer magnitude;",
                "    integer lut_index;",
                "    logic signed [13:0] positive;",
                "    begin",
                "      magnitude = value < 0 ? -integer'($signed(value)) : integer'($signed(value));",
                "      if (magnitude >= 4096) lut_index = 4096;",
                "      else lut_index = magnitude;",
                "      case (lut_index)",
            ]
        )
        lines.extend(
            f"        {index}: positive = 14'sd{value};"
            for index, value in enumerate(tanh_values)
        )
        lines.extend(
            [
                "        default: positive = 14'sd1024;",
                "      endcase",
                "      q_tanh = value < 0 ? -positive : positive;",
                "    end",
                "  endfunction",
                "",
            ]
        )
    lines.extend([
        f"  assign active_edges_per_engine_o = 32'd{total_edges};",
        f"  assign logical_neurons_total_o = 32'd{total_neurons};",
        "",
        "  typedef enum logic [2:0] {",
        "    E_IDLE,",
        "    E_LOAD_OBS,",
        "    E_TICK_ENCODER,",
        "    E_LOAD_LATENT,",
        "    E_TICK_ROLES,",
        "    E_DONE",
        "  } engine_st_e;",
        "",
        "  engine_st_e engine_st_q;",
        f"  logic [{load_idx_w - 1}:0] load_idx_q;",
        f"  logic signed {obs_bits} observation_shift_q;",
        f"  logic signed {obs_bits} transition_context_shift_q;",
        f"  logic signed {latent_bits} latent_shift_q;",
        "",
    ])

    role_done_terms = []
    for role, block_module, manifest in blocks:
        widths = [int(v) for v in manifest["widths"]]  # type: ignore[index]
        networks = int(manifest["networks"])
        final_width = networks * max(widths) * 14
        net_addr_w = clog2_width(networks)
        layer_addr_w = clog2_width(len(widths))
        idx_addr_w = clog2_width(max(widths))
        load_layer_width = max(layer_addr_w, 1)
        tick_wire = f"{role}_tick_o"
        tick_in_wire = f"{role}_tick_i"
        done_wire = f"{role}_done_q"
        started_wire = f"{role}_started_q"
        load_wire = f"{role}_load_x"
        load_layer_wire = f"{role}_load_layer"
        load_value_wire = f"{role}_load_value_q"
        final_wire = f"{role}_final_x_flat_q"
        if role != "encoder":
            role_done_terms.append(f"{done_wire}")
        lines.extend(
            [
                f"  logic {tick_in_wire};",
                f"  logic {tick_wire};",
                f"  logic {done_wire};",
                f"  logic {started_wire};",
                f"  logic {load_wire};",
                f"  logic [{load_layer_width - 1}:0] {load_layer_wire};",
                f"  logic signed [13:0] {load_value_wire};",
                f"  logic signed [{final_width - 1}:0] {final_wire};",
                "",
                f"  {block_module} u_{role} (",
                "    .clk(clk),",
                "    .rst_n(rst_n),",
                "    .state_reset_i(state_reset_i),",
                f"    .tick_i({tick_in_wire}),",
                "    .learn_enable_i(learn_enable_i),",
                "    .alpha_q_i(alpha_q_i),",
                "    .gamma_q_i(gamma_q_i),",
                f"    .load_x_i({load_wire}),",
                f"    .load_network_i({net_addr_w}'d0),",
                f"    .load_layer_i({layer_addr_w}'({load_layer_wire})),",
                f"    .load_index_i({idx_addr_w}'(load_idx_q)),",
                f"    .load_value_q_i({load_value_wire}),",
                f"    .tick_o({tick_wire}),",
                f"    .final_x_flat_q_o({final_wire})",
                "  );",
                "",
            ]
        )
    encoder_top_slice = "latent_shift_q[13:0]"
    all_roles_done = " & ".join(role_done_terms)
    action_assignments = (
        [
            f"  assign action_q_o[{axis * 14} +: 14] = q_tanh(policy_final_x_flat_q[{axis * 14} +: 14]);"
            for axis in range(int(policy["top"]))
        ]
        if policy["output_activation"] == "tanh"
        else [f"  assign action_q_o = policy_final_x_flat_q[{q_bus_bits(int(policy['top'])) - 1}:0];"]
    )
    lines.extend(
        [
            f"  assign latent_state_q_o = encoder_final_x_flat_q[{q_bus_bits(latent_load_count) - 1}:0];",
            f"  assign decoder_recon_q_o = decoder_final_x_flat_q[{q_bus_bits(int(decoder['top'])) - 1}:0];",
            f"  assign transition_prediction_q_o = transition_final_x_flat_q[{q_bus_bits(int(transition['top'])) - 1}:0];",
            *action_assignments,
            f"  for (genvar value_n = 0; value_n < {int(value['networks'])}; value_n++) begin : G_VALUE_OUT",
            f"    assign value_q_o[value_n*{q_bus_bits(int(value['top']))} +: {q_bus_bits(int(value['top']))}] = value_final_x_flat_q[value_n*{int(value['max_width']) * 14} +: {q_bus_bits(int(value['top']))}];",
            "  end",
            "",
            "  always_comb begin",
        ]
    )
    for role, _block_module, _manifest in blocks:
        lines.extend(
            [
                f"    {role}_tick_i = 1'b0;",
                f"    {role}_load_x = 1'b0;",
                f"    {role}_load_layer = '0;",
                f"    {role}_load_value_q = 14'sd0;",
            ]
        )
    lines.extend(
        [
            "    unique case (engine_st_q)",
            "      E_LOAD_OBS: begin",
            f"        encoder_load_x = (load_idx_q < {int(encoder['bottom'])});",
            "        encoder_load_layer = '0;",
            "        encoder_load_value_q = observation_shift_q[13:0];",
            f"        transition_load_x = (load_idx_q < {int(transition['bottom'])});",
            "        transition_load_layer = '0;",
            "        transition_load_value_q = transition_context_shift_q[13:0];",
            "      end",
            "      E_TICK_ENCODER: begin",
            "        encoder_tick_i = !encoder_done_q && !encoder_started_q;",
            "      end",
            "      E_LOAD_LATENT: begin",
            f"        policy_load_x = (load_idx_q < {int(policy['bottom'])});",
            "        policy_load_layer = '0;",
            f"        policy_load_value_q = {encoder_top_slice};",
            f"        value_load_x = (load_idx_q < {int(value['bottom'])});",
            "        value_load_layer = '0;",
            f"        value_load_value_q = {encoder_top_slice};",
            f"        decoder_load_x = (load_idx_q < {int(decoder['top'])});",
            f"        decoder_load_layer = {clog2_width(decoder['layers'])}'d{int(decoder['layers']) - 1};",
            f"        decoder_load_value_q = {encoder_top_slice};",
            "      end",
            "      E_TICK_ROLES: begin",
            "        transition_tick_i = !transition_done_q && !transition_started_q;",
            "        decoder_tick_i = !decoder_done_q && !decoder_started_q;",
            "        policy_tick_i = !policy_done_q && !policy_started_q;",
            "        value_tick_i = !value_done_q && !value_started_q;",
            "      end",
            "      default: begin",
            "      end",
            "    endcase",
            "  end",
            "",
            "  always_ff @(posedge clk) begin",
            "    if (!rst_n || state_reset_i) begin",
            "      engine_st_q <= E_IDLE;",
            "      load_idx_q <= '0;",
            "      observation_shift_q <= '0;",
            "      transition_context_shift_q <= '0;",
            "      latent_shift_q <= '0;",
            "      tick_o <= 1'b0;",
        ]
    )
    for role, _block_module, _manifest in blocks:
        lines.append(f"      {role}_done_q <= 1'b0;")
        lines.append(f"      {role}_started_q <= 1'b0;")
    lines.extend(
        [
            "    end else begin",
            "      tick_o <= 1'b0;",
            "      if (encoder_tick_o) encoder_done_q <= 1'b1;",
            "      if (transition_tick_o) transition_done_q <= 1'b1;",
            "      if (decoder_tick_o) decoder_done_q <= 1'b1;",
            "      if (policy_tick_o) policy_done_q <= 1'b1;",
            "      if (value_tick_o) value_done_q <= 1'b1;",
            "      if (encoder_tick_i) encoder_started_q <= 1'b1;",
            "      if (transition_tick_i) transition_started_q <= 1'b1;",
            "      if (decoder_tick_i) decoder_started_q <= 1'b1;",
            "      if (policy_tick_i) policy_started_q <= 1'b1;",
            "      if (value_tick_i) value_started_q <= 1'b1;",
            "",
            "      unique case (engine_st_q)",
            "        E_IDLE: begin",
            "          if (tick_i) begin",
            "            load_idx_q <= '0;",
            "            observation_shift_q <= observation_q_i;",
            "            transition_context_shift_q <= transition_context_q_i;",
            "            encoder_done_q <= 1'b0;",
            "            encoder_started_q <= 1'b0;",
            "            transition_done_q <= 1'b0;",
            "            transition_started_q <= 1'b0;",
            "            decoder_done_q <= 1'b0;",
            "            decoder_started_q <= 1'b0;",
            "            policy_done_q <= 1'b0;",
            "            policy_started_q <= 1'b0;",
            "            value_done_q <= 1'b0;",
            "            value_started_q <= 1'b0;",
            "            engine_st_q <= E_LOAD_OBS;",
            "          end",
            "        end",
            "        E_LOAD_OBS: begin",
            "          observation_shift_q <= observation_shift_q >>> 14;",
            "          transition_context_shift_q <= transition_context_shift_q >>> 14;",
            f"          if (load_idx_q == {load_idx_w}'d{obs_load_count - 1}) begin",
            "            load_idx_q <= '0;",
            "            engine_st_q <= E_TICK_ENCODER;",
            "          end else begin",
            "            load_idx_q <= load_idx_q + 1'b1;",
            "          end",
            "        end",
            "        E_TICK_ENCODER: begin",
            "          if (encoder_tick_o) begin",
            "            load_idx_q <= '0;",
            f"            latent_shift_q <= encoder_final_x_flat_q[{q_bus_bits(latent_load_count) - 1}:0];",
            "            engine_st_q <= E_LOAD_LATENT;",
            "          end",
            "        end",
            "        E_LOAD_LATENT: begin",
            "          latent_shift_q <= latent_shift_q >>> 14;",
            f"          if (load_idx_q == {load_idx_w}'d{latent_load_count - 1}) begin",
            "            load_idx_q <= '0;",
            "            transition_done_q <= 1'b0;",
            "            transition_started_q <= 1'b0;",
            "            decoder_done_q <= 1'b0;",
            "            decoder_started_q <= 1'b0;",
            "            policy_done_q <= 1'b0;",
            "            policy_started_q <= 1'b0;",
            "            value_done_q <= 1'b0;",
            "            value_started_q <= 1'b0;",
            "            engine_st_q <= E_TICK_ROLES;",
            "          end else begin",
            "            load_idx_q <= load_idx_q + 1'b1;",
            "          end",
            "        end",
            "        E_TICK_ROLES: begin",
            f"          if ({all_roles_done}) begin",
            "            engine_st_q <= E_DONE;",
            "          end",
            "        end",
            "        E_DONE: begin",
            "          tick_o <= 1'b1;",
            "          engine_st_q <= E_IDLE;",
            "        end",
            "        default: engine_st_q <= E_IDLE;",
            "      endcase",
            "    end",
            "  end",
            "endmodule",
            "",
            "`default_nettype wire",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="ascii")

"""
RTL version A vs RTL version B

In this repo, it is used for:
original engine RTL
vs
local-core engine RTL
"""
def write_engine_compare_tb(
    path: Path,
    *,
    ref_module: str,
    dut_module: str,
    tb_module: str,
    blocks: list[tuple[str, str, dict[str, object]]],
    total_edges: int,
    total_neurons: int,
    ticks: int,
) -> None:
    role_widths = {
        role: [int(v) for v in manifest["widths"]]  # type: ignore[index]
        for role, _block_module, manifest in blocks
    }
    obs_count = max(role_widths["encoder"][0], role_widths["transition"][0])
    latent_count = role_widths["encoder"][-1]
    action_count = role_widths["policy"][-1]
    value_count = role_widths["value"][-1]
    decoder_count = role_widths["decoder"][-1]
    transition_count = role_widths["transition"][-1]
    obs_values = [1024, -512, 256, 0, 768, -1024, 128, 512][:obs_count]
    transition_values = [-256, 640, -128, 384, 0, 1024, -768, 256][:obs_count]

    lines = [
        "`timescale 1ns/1ps",
        "`default_nettype none",
        "",
        f"module {tb_module};",
        "  logic clk = 1'b0;",
        "  logic rst_n = 1'b0;",
        "  logic state_reset_i = 1'b0;",
        "  logic tick_i = 1'b0;",
        "  logic learn_enable_i = 1'b0;",
        "  logic signed [13:0] alpha_q_i = 14'sd102;",
        "  logic signed [13:0] gamma_q_i = 14'sd102;",
        f"  logic signed {q_bus_decl(obs_count)} observation_q_i = '0;",
        f"  logic signed {q_bus_decl(obs_count)} transition_context_q_i = '0;",
        "  logic ref_tick_o;",
        "  logic dut_tick_o;",
        f"  logic signed {q_bus_decl(action_count)} ref_action_q_o;",
        f"  logic signed {q_bus_decl(action_count)} dut_action_q_o;",
        f"  logic signed {q_bus_decl(value_count)} ref_value_q_o;",
        f"  logic signed {q_bus_decl(value_count)} dut_value_q_o;",
        f"  logic signed {q_bus_decl(latent_count)} ref_latent_state_q_o;",
        f"  logic signed {q_bus_decl(latent_count)} dut_latent_state_q_o;",
        f"  logic signed {q_bus_decl(decoder_count)} ref_decoder_recon_q_o;",
        f"  logic signed {q_bus_decl(decoder_count)} dut_decoder_recon_q_o;",
        f"  logic signed {q_bus_decl(transition_count)} ref_transition_prediction_q_o;",
        f"  logic signed {q_bus_decl(transition_count)} dut_transition_prediction_q_o;",
        "  logic [31:0] ref_active_edges_per_engine_o;",
        "  logic [31:0] dut_active_edges_per_engine_o;",
        "  logic [31:0] ref_logical_neurons_total_o;",
        "  logic [31:0] dut_logical_neurons_total_o;",
        "",
        "  always #5 clk = ~clk;",
        "",
    ]
    for instance, module, prefix in [("ref_inst", ref_module, "ref"), ("dut_inst", dut_module, "dut")]:
        lines.extend(
            [
                f"  {module} {instance} (",
                "    .clk(clk),",
                "    .rst_n(rst_n),",
                "    .state_reset_i(state_reset_i),",
                "    .tick_i(tick_i),",
                "    .learn_enable_i(learn_enable_i),",
                "    .alpha_q_i(alpha_q_i),",
                "    .gamma_q_i(gamma_q_i),",
                "    .observation_q_i(observation_q_i),",
                "    .transition_context_q_i(transition_context_q_i),",
                f"    .tick_o({prefix}_tick_o),",
                f"    .action_q_o({prefix}_action_q_o),",
                f"    .value_q_o({prefix}_value_q_o),",
                f"    .latent_state_q_o({prefix}_latent_state_q_o),",
                f"    .decoder_recon_q_o({prefix}_decoder_recon_q_o),",
                f"    .transition_prediction_q_o({prefix}_transition_prediction_q_o),",
                f"    .active_edges_per_engine_o({prefix}_active_edges_per_engine_o),",
                f"    .logical_neurons_total_o({prefix}_logical_neurons_total_o)",
                "  );",
                "",
            ]
        )
    lines.extend(
        [
            "  task automatic do_tick(input int tick_no);",
            "    begin",
            "      @(negedge clk);",
            "      tick_i = 1'b1;",
            "      @(posedge clk);",
            "      @(negedge clk);",
            "      tick_i = 1'b0;",
            "      for (int wait_cycle = 0; wait_cycle < 200000; wait_cycle++) begin",
            "        @(posedge clk);",
            "        if (ref_tick_o || dut_tick_o) begin",
            "          if (!(ref_tick_o && dut_tick_o)) $fatal(1, \"engine tick mismatch on tick %0d\", tick_no);",
            "          @(negedge clk);",
            "          #1;",
            "          if (ref_action_q_o !== dut_action_q_o) $fatal(1, \"action mismatch on tick %0d\", tick_no);",
            "          if (ref_value_q_o !== dut_value_q_o) $fatal(1, \"value mismatch on tick %0d\", tick_no);",
            "          if (ref_latent_state_q_o !== dut_latent_state_q_o) $fatal(1, \"latent mismatch on tick %0d\", tick_no);",
            "          if (ref_decoder_recon_q_o !== dut_decoder_recon_q_o) $fatal(1, \"decoder mismatch on tick %0d\", tick_no);",
            "          if (ref_transition_prediction_q_o !== dut_transition_prediction_q_o) $fatal(1, \"transition mismatch on tick %0d\", tick_no);",
            "          return;",
            "        end",
            "      end",
            "      $fatal(1, \"timeout waiting for engine tick_o on tick %0d\", tick_no);",
            "    end",
            "  endtask",
            "",
            "  initial begin",
            "    repeat (2) @(posedge clk);",
            "    rst_n = 1'b1;",
            "    repeat (1) @(posedge clk);",
            f"    if (ref_active_edges_per_engine_o !== 32'd{total_edges}) $fatal(1, \"ref edge count mismatch\");",
            f"    if (dut_active_edges_per_engine_o !== 32'd{total_edges}) $fatal(1, \"dut edge count mismatch\");",
            f"    if (ref_logical_neurons_total_o !== 32'd{total_neurons}) $fatal(1, \"ref neuron count mismatch\");",
            f"    if (dut_logical_neurons_total_o !== 32'd{total_neurons}) $fatal(1, \"dut neuron count mismatch\");",
        ]
    )
    for idx, value in enumerate(obs_values):
        lines.append(f"    observation_q_i[{idx * 14} +: 14] = {sv_q(value)};")
    for idx, value in enumerate(transition_values):
        lines.append(f"    transition_context_q_i[{idx * 14} +: 14] = {sv_q(value)};")
    for tick_idx in range(ticks):
        lines.append(f"    do_tick({tick_idx + 1});")
    lines.extend(
        [
            f"    $display(\"PASS {tb_module}\");",
            "    $finish;",
            "  end",
            "endmodule",
            "",
            "`default_nettype wire",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="ascii")

"""
Given the five role manifests,
compute expected engine outputs in Python,
then write a SystemVerilog testbench that checks the RTL engine matches them
"""
def write_engine_equiv_tb(
    path: Path,
    *,
    module: str,
    blocks: list[tuple[str, str, dict[str, object]]],
    total_edges: int,
    total_neurons: int,
    ticks: int,
) -> str:
    manifests = {role: manifest for role, _block_module, manifest in blocks}
    role_widths = {
        role: [int(v) for v in manifest["widths"]]  # type: ignore[index]
        for role, manifest in manifests.items()
    }
    obs_count = max(role_widths["encoder"][0], role_widths["transition"][0])
    latent_count = role_widths["encoder"][-1]
    action_count = role_widths["policy"][-1]
    value_count = role_widths["value"][-1]
    decoder_count = role_widths["decoder"][-1]
    transition_count = role_widths["transition"][-1]
    # Keep smoke-test stimuli inside signed 14-bit Q4.10 range even for wide
    # Humanoid-scale observation vectors.
    obs_q = [((idx % 64) - 32) * 16 for idx in range(obs_count)]
    transition_context_q = [((idx % 64) - 32) * 8 for idx in range(obs_count)]
    role_state: dict[str, list[list[int]] | None] = {role: None for role in role_widths}

    def initial_for(role: str, overrides: dict[int, list[int]]) -> dict[int, list[int]]:
        initial: dict[int, list[int]] = {}
        prior = role_state[role]
        if prior is not None:
            for layer_idx, width in enumerate(role_widths[role]):
                initial[layer_idx] = prior[layer_idx][:width]
        for layer_idx, values in overrides.items():
            initial[layer_idx] = values[: role_widths[role][layer_idx]]
        return initial

    expected_by_tick = []
    for _ in range(max(ticks, 1)):
        encoder_x, *_ = simulate(
            manifests["encoder"],
            ticks=1,
            act_kind=1,
            gamma_q=102,
            alpha_q=102,
            learn=False,
            initial_x_q=initial_for("encoder", {0: obs_q[: role_widths["encoder"][0]]}),
        )
        role_state["encoder"] = encoder_x[0]
        latent_q = encoder_x[0][-1][:latent_count]

        transition_x, *_ = simulate(
            manifests["transition"],
            ticks=1,
            act_kind=1,
            gamma_q=102,
            alpha_q=102,
            learn=False,
            initial_x_q=initial_for("transition", {0: transition_context_q[: role_widths["transition"][0]]}),
        )
        role_state["transition"] = transition_x[0]

        decoder_x, *_ = simulate(
            manifests["decoder"],
            ticks=1,
            act_kind=1,
            gamma_q=102,
            alpha_q=102,
            learn=False,
            initial_x_q=initial_for("decoder", {len(role_widths["decoder"]) - 1: latent_q[: role_widths["decoder"][-1]]}),
        )
        role_state["decoder"] = decoder_x[0]

        policy_x, *_ = simulate(
            manifests["policy"],
            ticks=1,
            act_kind=1,
            gamma_q=102,
            alpha_q=102,
            learn=False,
            initial_x_q=initial_for("policy", {0: latent_q[: role_widths["policy"][0]]}),
        )
        role_state["policy"] = policy_x[0]

        value_x, *_ = simulate(
            manifests["value"],
            ticks=1,
            act_kind=1,
            gamma_q=102,
            alpha_q=102,
            learn=False,
            initial_x_q=initial_for("value", {0: latent_q[: role_widths["value"][0]]}),
        )
        role_state["value"] = value_x[0]

        expected_by_tick.append(
            {
                "latent_state_q_o": latent_q,
                "action_q_o": policy_x[0][-1][:action_count],
                "value_q_o": value_x[0][-1][:value_count],
                "decoder_recon_q_o": decoder_x[0][-1][:decoder_count],
                "transition_prediction_q_o": transition_x[0][-1][:transition_count],
            }
        )
    tb_module = f"tb_{module}_engine_equiv"
    lines = [
        "`timescale 1ns/1ps",
        "`default_nettype none",
        "",
        f"module {tb_module};",
        "  logic clk = 1'b0;",
        "  logic rst_n = 1'b0;",
        "  logic state_reset_i = 1'b0;",
        "  logic tick_i = 1'b0;",
        "  logic learn_enable_i = 1'b0;",
        "  logic signed [13:0] alpha_q_i = 14'sd102;",
        "  logic signed [13:0] gamma_q_i = 14'sd102;",
        f"  logic signed {q_bus_decl(obs_count)} observation_q_i = '0;",
        f"  logic signed {q_bus_decl(obs_count)} transition_context_q_i = '0;",
        "  logic tick_o;",
        f"  logic signed {q_bus_decl(action_count)} action_q_o;",
        f"  logic signed {q_bus_decl(value_count)} value_q_o;",
        f"  logic signed {q_bus_decl(latent_count)} latent_state_q_o;",
        f"  logic signed {q_bus_decl(decoder_count)} decoder_recon_q_o;",
        f"  logic signed {q_bus_decl(transition_count)} transition_prediction_q_o;",
        "  logic [31:0] active_edges_per_engine_o;",
        "  logic [31:0] logical_neurons_total_o;",
        "  logic seen_tick;",
        "",
        "  always #5 clk = ~clk;",
        "",
        f"  {module} dut (",
        "    .clk(clk),",
        "    .rst_n(rst_n),",
        "    .state_reset_i(state_reset_i),",
        "    .tick_i(tick_i),",
        "    .learn_enable_i(learn_enable_i),",
        "    .alpha_q_i(alpha_q_i),",
        "    .gamma_q_i(gamma_q_i),",
        "    .observation_q_i(observation_q_i),",
        "    .transition_context_q_i(transition_context_q_i),",
        "    .tick_o(tick_o),",
        "    .action_q_o(action_q_o),",
        "    .value_q_o(value_q_o),",
        "    .latent_state_q_o(latent_state_q_o),",
        "    .decoder_recon_q_o(decoder_recon_q_o),",
        "    .transition_prediction_q_o(transition_prediction_q_o),",
        "    .active_edges_per_engine_o(active_edges_per_engine_o),",
        "    .logical_neurons_total_o(logical_neurons_total_o)",
        "  );",
        "",
        "  initial begin",
    ]
    for idx, value in enumerate(obs_q):
        lines.append(f"    observation_q_i[({idx}*14) +: 14] = {sv_q(value)};")
        lines.append(f"    transition_context_q_i[({idx}*14) +: 14] = {sv_q(transition_context_q[idx])};")
    lines.extend(
        [
            "    repeat (2) @(posedge clk);",
            "    rst_n = 1'b1;",
            "    repeat (1) @(posedge clk);",
            f"    if (active_edges_per_engine_o !== 32'd{total_edges}) $fatal(1, \"engine edge count mismatch\");",
            f"    if (logical_neurons_total_o !== 32'd{total_neurons}) $fatal(1, \"engine neuron count mismatch\");",
        ]
    )
    for tick_idx, expected in enumerate(expected_by_tick):
        lines.extend(
            [
                "    @(negedge clk);",
                "    tick_i = 1'b1;",
                "    @(posedge clk);",
                "    @(negedge clk);",
                "    tick_i = 1'b0;",
                "    seen_tick = 1'b0;",
                "    for (int wait_cycle = 0; wait_cycle < 100000; wait_cycle++) begin",
                "      @(posedge clk);",
                "      if (tick_o) begin",
                "        seen_tick = 1'b1;",
                "        @(negedge clk);",
                "        #1;",
                "        break;",
                "      end",
                "    end",
                f"    if (!seen_tick) $fatal(1, \"engine tick_o did not rise on timestep {tick_idx + 1}\");",
            ]
        )
        for signal, values in expected.items():
            for idx, value in enumerate(values):
                lines.append(
                    f"    if ({signal}[({idx}*14) +: 14] !== {sv_q(value)}) "
                    f"$fatal(1, \"timestep {tick_idx + 1} {signal} idx {idx} mismatch: got %0d\", {signal}[({idx}*14) +: 14]);"
                )
    lines.extend(
        [
            f"    $display(\"PASS {tb_module}\");",
            "    $finish;",
            "  end",
            "endmodule",
            "",
            "`default_nettype wire",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="ascii")
    return tb_module




def _trunc_div(numerator: int, denominator: int) -> int:
    if denominator == 0:
        raise ZeroDivisionError("fixed-point adaptive update denominator is zero")
    sign = -1 if (numerator < 0) != (denominator < 0) else 1
    return sign * (abs(numerator) // abs(denominator))


def _adaptive_pc_fixed_step(
    state: tuple[int, int, int, int, int],
    gradient: int,
    *,
    beta1: int,
    beta2: int,
    learning_rate: int,
    epsilon: int,
    frac_bits: int = 20,
    beta_frac_bits: int = 30,
) -> tuple[int, int, int, int, int]:
    """Independent integer reference for one local adaptive-PC synapse."""
    weight, first, second, beta1_power, beta2_power = state
    beta_one = 1 << beta_frac_bits
    first = (
        beta1 * first + (beta_one - beta1) * gradient
    ) >> beta_frac_bits
    gradient_square = (gradient * gradient) >> frac_bits
    second = (
        beta2 * second + (beta_one - beta2) * gradient_square
    ) >> beta_frac_bits
    beta1_power = (beta1_power * beta1) >> beta_frac_bits
    beta2_power = (beta2_power * beta2) >> beta_frac_bits
    correction1 = beta_one - beta1_power
    correction2 = beta_one - beta2_power
    first_hat = _trunc_div(first << beta_frac_bits, correction1)
    second_hat = (second << beta_frac_bits) // correction2
    root = math.isqrt(max(second_hat, 0) << frac_bits)
    normalized = _trunc_div(first_hat << frac_bits, root + epsilon)
    delta = (learning_rate * normalized) >> frac_bits
    return weight - delta, first, second, beta1_power, beta2_power


def write_adaptive_pc_synapse_rtl(path: Path, module: str) -> None:
    """Emit a local fixed-point w/m/v adaptive predictive-coding synapse."""
    path.write_text(f'''`timescale 1ns/1ps
`default_nettype none
module {module} #(
  parameter integer FRAC_BITS=20,
  parameter integer BETA_FRAC_BITS=30
)(
  input logic clk,input logic rst_n,input logic load_i,input logic update_i,
  input logic signed[63:0] weight_i,first_i,
  input logic[63:0] second_i,
  input logic[31:0] beta1_power_i,beta2_power_i,
  input logic signed[47:0] gradient_i,
  input logic[31:0] beta1_i,beta2_i,
  input logic signed[31:0] learning_rate_i,
  input logic[31:0] epsilon_i,
  output logic signed[63:0] weight_o,first_o,
  output logic[63:0] second_o,
  output logic[31:0] beta1_power_o,beta2_power_o
);
  localparam logic[31:0] BETA_ONE=32'(1<<BETA_FRAC_BITS);
  localparam logic[63:0] FRAC_ONE=64'(1<<FRAC_BITS);
  logic signed[63:0] weight_q,first_q;
  logic[63:0] second_q; logic[31:0] beta1_power_q,beta2_power_q;
  logic signed[127:0] first_mix,gradient_square,first_extended,first_hat_num,norm_extended,norm_num,delta_product,correction1_extended,denominator_extended;
  logic[127:0] second_mix,second_extended,second_hat_num,root_extended,root_input;
  logic signed[63:0] first_next,first_hat,normalized,delta,weight_next;
  logic[63:0] gradient_square_q,second_next,second_hat,root,denominator;
  logic[63:0] beta1_power_product,beta2_power_product;
  logic[31:0] beta1_power_next,beta2_power_next,correction1,correction2;

  function automatic [63:0] isqrt128(input logic[127:0] value);
    logic[127:0] remainder,result,bit_value;
    integer index;
    begin
      remainder=value; result='0; bit_value=128'(1)<<126;
      for(index=0;index<64;index=index+1) begin
        if(bit_value>remainder) bit_value=bit_value>>2;
      end
      for(index=0;index<64;index=index+1) begin
        if(bit_value!=0) begin
          if(remainder>=result+bit_value) begin
            remainder=remainder-(result+bit_value);
            result=(result>>1)+bit_value;
          end else result=result>>1;
          bit_value=bit_value>>2;
        end
      end
      isqrt128=result[63:0];
    end
  endfunction

  always_comb begin
    first_mix=$signed(first_q)*$signed({{1'b0,beta1_i}})
      +$signed(gradient_i)*$signed({{1'b0,(BETA_ONE-beta1_i)}});
    first_next=first_mix>>>BETA_FRAC_BITS;
    gradient_square=$signed(gradient_i)*$signed(gradient_i);
    gradient_square_q=gradient_square>>>FRAC_BITS;
    second_mix=second_q*beta2_i+gradient_square_q*(BETA_ONE-beta2_i);
    second_next=second_mix>>BETA_FRAC_BITS;
    beta1_power_product=beta1_power_q*beta1_i;
    beta2_power_product=beta2_power_q*beta2_i;
    beta1_power_next=beta1_power_product>>BETA_FRAC_BITS;
    beta2_power_next=beta2_power_product>>BETA_FRAC_BITS;
    correction1=BETA_ONE-beta1_power_next;
    correction2=BETA_ONE-beta2_power_next;
    correction1_extended=$signed({{96'd0,correction1}});
    first_extended={{{{64{{first_next[63]}}}},first_next}};
    first_hat_num=first_extended<<<BETA_FRAC_BITS;
    if(correction1==0) first_hat='0;
    else first_hat=$signed(first_hat_num)/$signed(correction1_extended);
    second_extended={{64'd0,second_next}};
    second_hat_num=second_extended<<BETA_FRAC_BITS;
    second_hat=(correction2==0)?'0:second_hat_num/correction2;
    root_extended={{64'd0,second_hat}};
    root_input=root_extended<<FRAC_BITS;
    root=isqrt128(root_input); denominator=root+epsilon_i;
    denominator_extended=$signed({{64'd0,denominator}});
    norm_extended={{{{64{{first_hat[63]}}}},first_hat}};
    norm_num=norm_extended<<<FRAC_BITS;
    if(denominator==0) normalized='0;
    else normalized=$signed(norm_num)/$signed(denominator_extended);
    delta_product=$signed(learning_rate_i)*$signed(normalized);
    delta=delta_product>>>FRAC_BITS; weight_next=weight_q-delta;
    weight_o=weight_q;first_o=first_q;second_o=second_q;
    beta1_power_o=beta1_power_q;beta2_power_o=beta2_power_q;
  end
  always_ff @(posedge clk) begin
    if(!rst_n) begin
      weight_q<='0;first_q<='0;second_q<='0;
      beta1_power_q<=BETA_ONE;beta2_power_q<=BETA_ONE;
    end else if(load_i) begin
      weight_q<=weight_i;first_q<=first_i;second_q<=second_i;
      beta1_power_q<=beta1_power_i;beta2_power_q<=beta2_power_i;
    end else if(update_i) begin
      weight_q<=weight_next;first_q<=first_next;second_q<=second_next;
      beta1_power_q<=beta1_power_next;beta2_power_q<=beta2_power_next;
    end
  end
endmodule
`default_nettype wire
''',encoding="ascii")


def write_adaptive_pc_synapse_test(path: Path, module: str) -> None:
    frac_bits,beta_frac_bits=20,30
    beta1=round(.9*(1<<beta_frac_bits));beta2=round(.999*(1<<beta_frac_bits))
    learning_rate=round(3e-4*(1<<frac_bits));epsilon=1
    gradients=[round(value*(1<<frac_bits)) for value in (.25,-.5,.125,.75,-.2,.05)]
    state=(round(.1*(1<<frac_bits)),0,0,1<<beta_frac_bits,1<<beta_frac_bits)
    expected=[]
    for gradient in gradients:
        state=_adaptive_pc_fixed_step(
            state,gradient,beta1=beta1,beta2=beta2,
            learning_rate=learning_rate,epsilon=epsilon,
            frac_bits=frac_bits,beta_frac_bits=beta_frac_bits,
        );expected.append(state)
    def signed_literal(width: int, value: int) -> str:
        return f"-{width}'sd{abs(value)}" if value < 0 else f"{width}'sd{value}"
    gradient_text=", ".join(signed_literal(48,value) for value in gradients)
    checks=[]
    for index,(weight,first,second,power1,power2) in enumerate(expected):
        checks.append(
            f'''gradient_i=gradients[{index}];update_i=1;@(negedge clk);update_i=0;
    if(weight_o!=={signed_literal(64,weight)})$fatal(1,"weight step {index}: %0d first=%0d second=%0d p1=%0d p2=%0d next_first_hat=%0d next_root=%0d next_norm=%0d next_delta=%0d",weight_o,first_o,second_o,beta1_power_o,beta2_power_o,dut.first_hat,dut.root,dut.normalized,dut.delta);
    if(first_o!=={signed_literal(64,first)})$fatal(1,"first step {index}: %0d",first_o);
    if(second_o!==64'd{second})$fatal(1,"second step {index}: %0d",second_o);
    if(beta1_power_o!==32'd{power1})$fatal(1,"beta1 power step {index}: %0d",beta1_power_o);
    if(beta2_power_o!==32'd{power2})$fatal(1,"beta2 power step {index}: %0d",beta2_power_o);'''
        )
    path.write_text(f'''`timescale 1ns/1ps
module tb_{module};
  logic clk=0,rst_n=0,load_i=0,update_i=0;always #5 clk=~clk;
  logic signed[63:0]weight_i,first_i,weight_o,first_o;
  logic[63:0]second_i,second_o;logic[31:0]beta1_power_i,beta2_power_i,beta1_power_o,beta2_power_o;
  logic signed[47:0]gradient_i;logic[31:0]beta1_i=32'd{beta1},beta2_i=32'd{beta2};
  logic signed[31:0]learning_rate_i=32'sd{learning_rate};logic[31:0]epsilon_i=32'd{epsilon};
  logic signed[47:0]gradients[0:{len(gradients)-1}]='{{{gradient_text}}};
  {module} dut(.*);
  initial begin
    repeat(2)@(negedge clk);rst_n=1;weight_i=64'sd{round(.1*(1<<frac_bits))};first_i=0;second_i=0;
    beta1_power_i=32'd{1<<beta_frac_bits};beta2_power_i=32'd{1<<beta_frac_bits};load_i=1;@(negedge clk);load_i=0;
    {''.join(checks)}
    $display("PASS tb_{module} ({len(gradients)} consecutive local adaptive updates)");$finish;
  end
endmodule
''',encoding="ascii")


def write_adaptive_pc_neuron_rtl(
    path: Path, module: str, synapse_module: str, fanin: int = 4
) -> None:
    """Emit one neuron-owned adaptive synapse bank and local arithmetic lane."""
    index_width=max(1,(fanin-1).bit_length())
    path.write_text(f'''`timescale 1ns/1ps
`default_nettype none
module {module} #(
  parameter integer FANIN={fanin},parameter integer INDEX_WIDTH={index_width}
)(
  input logic clk,input logic rst_n,
  input logic load_i,input logic[INDEX_WIDTH-1:0]load_index_i,
  input logic signed[63:0]load_weight_i,load_first_i,input logic[63:0]load_second_i,
  input logic[31:0]load_beta1_power_i,load_beta2_power_i,
  input logic update_i,input logic[INDEX_WIDTH-1:0]update_index_i,
  input logic signed[47:0]gradient_i,input logic[31:0]beta1_i,beta2_i,
  input logic signed[31:0]learning_rate_i,input logic[31:0]epsilon_i,
  input logic[INDEX_WIDTH-1:0]read_index_i,
  output logic signed[63:0]read_weight_o,read_first_o,output logic[63:0]read_second_o,
  output logic[31:0]read_beta1_power_o,read_beta2_power_o,
  output logic busy_o,done_o
);
  logic signed[63:0]weight_mem[0:FANIN-1],first_mem[0:FANIN-1];
  logic[63:0]second_mem[0:FANIN-1];
  logic[31:0]beta1_power_mem[0:FANIN-1],beta2_power_mem[0:FANIN-1];
  logic[INDEX_WIDTH-1:0]active_index_q;logic[1:0]state_q;
  logic primitive_load,primitive_update;
  logic signed[63:0]primitive_weight_o,primitive_first_o;logic[63:0]primitive_second_o;
  logic[31:0]primitive_beta1_power_o,primitive_beta2_power_o;
  assign primitive_load=(state_q==0)&&update_i;
  assign primitive_update=(state_q==1);
  assign busy_o=(state_q!=0);
  assign read_weight_o=weight_mem[read_index_i];assign read_first_o=first_mem[read_index_i];
  assign read_second_o=second_mem[read_index_i];
  assign read_beta1_power_o=beta1_power_mem[read_index_i];
  assign read_beta2_power_o=beta2_power_mem[read_index_i];
  {synapse_module} arithmetic(
    .clk(clk),.rst_n(rst_n),.load_i(primitive_load),.update_i(primitive_update),
    .weight_i(weight_mem[update_index_i]),.first_i(first_mem[update_index_i]),
    .second_i(second_mem[update_index_i]),
    .beta1_power_i(beta1_power_mem[update_index_i]),.beta2_power_i(beta2_power_mem[update_index_i]),
    .gradient_i(gradient_i),.beta1_i(beta1_i),.beta2_i(beta2_i),
    .learning_rate_i(learning_rate_i),.epsilon_i(epsilon_i),
    .weight_o(primitive_weight_o),.first_o(primitive_first_o),.second_o(primitive_second_o),
    .beta1_power_o(primitive_beta1_power_o),.beta2_power_o(primitive_beta2_power_o));
  integer i;
  always_ff@(posedge clk)begin
    if(!rst_n)begin state_q<=0;active_index_q<=0;done_o<=0;
      for(i=0;i<FANIN;i=i+1)begin weight_mem[i]<=0;first_mem[i]<=0;second_mem[i]<=0;
        beta1_power_mem[i]<=32'(1<<30);beta2_power_mem[i]<=32'(1<<30);end
    end else begin
      done_o<=0;
      if(load_i&&state_q==0)begin weight_mem[load_index_i]<=load_weight_i;
        first_mem[load_index_i]<=load_first_i;second_mem[load_index_i]<=load_second_i;
        beta1_power_mem[load_index_i]<=load_beta1_power_i;beta2_power_mem[load_index_i]<=load_beta2_power_i;end
      case(state_q)
        0:if(update_i)begin active_index_q<=update_index_i;state_q<=1;end
        1:state_q<=2;
        2:begin weight_mem[active_index_q]<=primitive_weight_o;
          first_mem[active_index_q]<=primitive_first_o;second_mem[active_index_q]<=primitive_second_o;
          beta1_power_mem[active_index_q]<=primitive_beta1_power_o;
          beta2_power_mem[active_index_q]<=primitive_beta2_power_o;done_o<=1;state_q<=0;end
        default:state_q<=0;
      endcase
    end
  end
endmodule
`default_nettype wire
''',encoding="ascii")


def write_adaptive_pc_neuron_test(path: Path, module: str, fanin: int = 4) -> None:
    frac_bits,beta_frac_bits=20,30
    beta1=round(.9*(1<<beta_frac_bits));beta2=round(.999*(1<<beta_frac_bits))
    learning_rate=round(3e-4*(1<<frac_bits));epsilon=1
    states=[(round((.05*(index+1))*(1<<frac_bits)),0,0,1<<beta_frac_bits,1<<beta_frac_bits) for index in range(fanin)]
    gradient_rounds=(
        (.25,-.5,.125,.75),
        (-.2,.05,.4,-.1),
        (.1,.2,-.3,.6),
    )
    quantized_rounds=[]
    for values in gradient_rounds:
        quantized=[round(value*(1<<frac_bits)) for value in values]
        quantized_rounds.append(quantized)
        states=[_adaptive_pc_fixed_step(state,gradient,beta1=beta1,beta2=beta2,
            learning_rate=learning_rate,epsilon=epsilon,frac_bits=frac_bits,
            beta_frac_bits=beta_frac_bits) for state,gradient in zip(states,quantized,strict=True)]
    def lit(width: int,value: int) -> str:
        return f"-{width}'sd{abs(value)}" if value<0 else f"{width}'sd{value}"
    initial_weights=[round((.05*(index+1))*(1<<frac_bits)) for index in range(fanin)]
    loads="".join(
        f"load_index_i={index};load_weight_i={lit(64,weight)};load_i=1;@(negedge clk);load_i=0;"
        for index,weight in enumerate(initial_weights)
    )
    updates=""
    for gradients in quantized_rounds:
        updates += "".join(
            f"update_index_i={index};gradient_i={lit(48,gradient)};update_i=1;@(negedge clk);update_i=0;wait(done_o);@(negedge clk);"
            for index,gradient in enumerate(gradients)
        )
    checks="".join(
        f'''read_index_i={index};#1;
    if(read_weight_o!=={lit(64,state[0])})$fatal(1,"weight[{index}] %0d",read_weight_o);
    if(read_first_o!=={lit(64,state[1])})$fatal(1,"first[{index}] %0d",read_first_o);
    if(read_second_o!==64'd{state[2]})$fatal(1,"second[{index}] %0d",read_second_o);
    if(read_beta1_power_o!==32'd{state[3]})$fatal(1,"p1[{index}] %0d",read_beta1_power_o);
    if(read_beta2_power_o!==32'd{state[4]})$fatal(1,"p2[{index}] %0d",read_beta2_power_o);'''
        for index,state in enumerate(states)
    )
    path.write_text(f'''`timescale 1ns/1ps
module tb_{module};
  logic clk=0,rst_n=0,load_i=0,update_i=0;always #5 clk=~clk;
  logic[1:0]load_index_i,update_index_i,read_index_i;
  logic signed[63:0]load_weight_i,load_first_i=0,read_weight_o,read_first_o;
  logic[63:0]load_second_i=0,read_second_o;
  logic[31:0]load_beta1_power_i=32'd{1<<beta_frac_bits},load_beta2_power_i=32'd{1<<beta_frac_bits};
  logic signed[47:0]gradient_i;logic[31:0]beta1_i=32'd{beta1},beta2_i=32'd{beta2};
  logic signed[31:0]learning_rate_i=32'sd{learning_rate};logic[31:0]epsilon_i=1;
  logic[31:0]read_beta1_power_o,read_beta2_power_o;logic busy_o,done_o;
  {module} dut(.*);
  initial begin repeat(2)@(negedge clk);rst_n=1;{loads}{updates}{checks}
    $display("PASS tb_{module} ({fanin} local synapses, {len(gradient_rounds)} update rounds)");$finish;end
endmodule
''',encoding="ascii")


def write_adaptive_pc_five_role_rtl(
    path: Path, module: str, neuron_module: str
) -> None:
    """Emit fixed routing across the five adaptive PC role banks."""
    path.write_text(f'''`timescale 1ns/1ps
`default_nettype none
module {module}(
  input logic clk,input logic rst_n,input logic[2:0]role_i,
  input logic load_i,input logic[1:0]load_index_i,
  input logic signed[63:0]load_weight_i,load_first_i,input logic[63:0]load_second_i,
  input logic[31:0]load_beta1_power_i,load_beta2_power_i,
  input logic update_i,input logic[1:0]update_index_i,input logic signed[47:0]gradient_i,
  input logic[31:0]beta1_i,beta2_i,input logic signed[31:0]learning_rate_i,input logic[31:0]epsilon_i,
  input logic[1:0]read_index_i,
  output logic signed[63:0]read_weight_o,read_first_o,output logic[63:0]read_second_o,
  output logic[31:0]read_beta1_power_o,read_beta2_power_o,output logic busy_o,done_o
);
  logic signed[63:0]role_weight[0:4],role_first[0:4];logic[63:0]role_second[0:4];
  logic[31:0]role_power1[0:4],role_power2[0:4];logic role_busy[0:4],role_done[0:4];
  genvar role;
  generate for(role=0;role<5;role=role+1)begin:roles
    {neuron_module} bank(
      .clk(clk),.rst_n(rst_n),.load_i(load_i&&(role_i==role)),.load_index_i(load_index_i),
      .load_weight_i(load_weight_i),.load_first_i(load_first_i),.load_second_i(load_second_i),
      .load_beta1_power_i(load_beta1_power_i),.load_beta2_power_i(load_beta2_power_i),
      .update_i(update_i&&(role_i==role)),.update_index_i(update_index_i),.gradient_i(gradient_i),
      .beta1_i(beta1_i),.beta2_i(beta2_i),.learning_rate_i(learning_rate_i),.epsilon_i(epsilon_i),
      .read_index_i(read_index_i),.read_weight_o(role_weight[role]),.read_first_o(role_first[role]),
      .read_second_o(role_second[role]),.read_beta1_power_o(role_power1[role]),
      .read_beta2_power_o(role_power2[role]),.busy_o(role_busy[role]),.done_o(role_done[role]));
  end endgenerate
  always_comb begin
    if(role_i<5)begin read_weight_o=role_weight[role_i];read_first_o=role_first[role_i];
      read_second_o=role_second[role_i];read_beta1_power_o=role_power1[role_i];
      read_beta2_power_o=role_power2[role_i];busy_o=role_busy[role_i];done_o=role_done[role_i];end
    else begin read_weight_o=0;read_first_o=0;read_second_o=0;read_beta1_power_o=0;
      read_beta2_power_o=0;busy_o=0;done_o=0;end
  end
endmodule
`default_nettype wire
''',encoding="ascii")


def write_adaptive_pc_five_role_test(path: Path, module: str) -> None:
    frac_bits,beta_frac_bits=20,30
    beta1=round(.9*(1<<beta_frac_bits));beta2=round(.999*(1<<beta_frac_bits))
    learning_rate=round(3e-4*(1<<frac_bits));epsilon=1
    initial=[];gradients=[];expected=[]
    for role in range(5):
        weight=round((.1+.02*role)*(1<<frac_bits));gradient=round((.1*(role+1))*(1<<frac_bits))
        initial.append(weight);gradients.append(gradient)
        expected.append(_adaptive_pc_fixed_step((weight,0,0,1<<beta_frac_bits,1<<beta_frac_bits),gradient,
            beta1=beta1,beta2=beta2,learning_rate=learning_rate,epsilon=epsilon,
            frac_bits=frac_bits,beta_frac_bits=beta_frac_bits))
    def lit(width: int,value: int) -> str:
        return f"-{width}'sd{abs(value)}" if value<0 else f"{width}'sd{value}"
    sequence=""
    for role,(weight,gradient) in enumerate(zip(initial,gradients,strict=True)):
        sequence+=f"role_i={role};load_weight_i={lit(64,weight)};load_i=1;@(negedge clk);load_i=0;gradient_i={lit(48,gradient)};update_i=1;@(negedge clk);update_i=0;wait(done_o);@(negedge clk);"
    for role,state in enumerate(expected):
        sequence+=f'''role_i={role};#1;
    if(read_weight_o!=={lit(64,state[0])})$fatal(1,"role {role} weight %0d",read_weight_o);
    if(read_first_o!=={lit(64,state[1])})$fatal(1,"role {role} first %0d",read_first_o);
    if(read_second_o!==64'd{state[2]})$fatal(1,"role {role} second %0d",read_second_o);'''
    path.write_text(f'''`timescale 1ns/1ps
module tb_{module};
  logic clk=0,rst_n=0,load_i=0,update_i=0;always #5 clk=~clk;logic[2:0]role_i;
  logic[1:0]load_index_i=0,update_index_i=0,read_index_i=0;
  logic signed[63:0]load_weight_i,load_first_i=0,read_weight_o,read_first_o;
  logic[63:0]load_second_i=0,read_second_o;logic[31:0]load_beta1_power_i=32'd{1<<beta_frac_bits};
  logic[31:0]load_beta2_power_i=32'd{1<<beta_frac_bits},read_beta1_power_o,read_beta2_power_o;
  logic signed[47:0]gradient_i;logic[31:0]beta1_i=32'd{beta1},beta2_i=32'd{beta2};
  logic signed[31:0]learning_rate_i=32'sd{learning_rate};logic[31:0]epsilon_i=1;logic busy_o,done_o;
  {module} dut(.*);
  initial begin repeat(2)@(negedge clk);rst_n=1;{sequence}
    $display("PASS tb_{module} (encoder/decoder/transition/policy/G local banks)");$finish;end
endmodule
''',encoding="ascii")


def write_adaptive_pc_role_store_rtl(
    path: Path, module: str, synapse_module: str
) -> None:
    """Emit a complete role-local parameter store with one adaptive lane."""
    path.write_text(f'''`timescale 1ns/1ps
`default_nettype none
module {module} #(
  parameter integer PARAMETERS=306,
  parameter integer ADDRESS_WIDTH=PARAMETERS>1?$clog2(PARAMETERS):1
)(
  input logic clk,input logic rst_n,
  input logic load_i,input logic[ADDRESS_WIDTH-1:0]load_address_i,
  input logic signed[63:0]load_weight_i,load_first_i,input logic[63:0]load_second_i,
  input logic[31:0]load_beta1_power_i,load_beta2_power_i,
  input logic update_i,input logic[ADDRESS_WIDTH-1:0]update_address_i,
  input logic signed[47:0]gradient_i,input logic[31:0]beta1_i,beta2_i,
  input logic signed[31:0]learning_rate_i,input logic[31:0]epsilon_i,
  input logic[ADDRESS_WIDTH-1:0]read_address_i,
  output logic signed[63:0]read_weight_o,read_first_o,output logic[63:0]read_second_o,
  output logic[31:0]read_beta1_power_o,read_beta2_power_o,output logic busy_o,done_o
);
  logic signed[63:0]weight_mem[0:PARAMETERS-1],first_mem[0:PARAMETERS-1];
  logic[63:0]second_mem[0:PARAMETERS-1];
  logic[31:0]beta1_power_mem[0:PARAMETERS-1],beta2_power_mem[0:PARAMETERS-1];
  logic[ADDRESS_WIDTH-1:0]active_address_q;logic[1:0]state_q;
  logic primitive_load,primitive_update;logic signed[47:0]gradient_q;
  logic signed[63:0]primitive_weight_o,primitive_first_o;logic[63:0]primitive_second_o;
  logic[31:0]primitive_beta1_power_o,primitive_beta2_power_o;
  assign primitive_load=(state_q==0)&&update_i;assign primitive_update=(state_q==1);
  assign busy_o=(state_q!=0);
  assign read_weight_o=weight_mem[read_address_i];assign read_first_o=first_mem[read_address_i];
  assign read_second_o=second_mem[read_address_i];
  assign read_beta1_power_o=beta1_power_mem[read_address_i];
  assign read_beta2_power_o=beta2_power_mem[read_address_i];
  {synapse_module} arithmetic(
    .clk,.rst_n,.load_i(primitive_load),.update_i(primitive_update),
    .weight_i(weight_mem[update_address_i]),.first_i(first_mem[update_address_i]),
    .second_i(second_mem[update_address_i]),.beta1_power_i(beta1_power_mem[update_address_i]),
    .beta2_power_i(beta2_power_mem[update_address_i]),.gradient_i(gradient_q),
    .beta1_i,.beta2_i,.learning_rate_i,.epsilon_i,
    .weight_o(primitive_weight_o),.first_o(primitive_first_o),.second_o(primitive_second_o),
    .beta1_power_o(primitive_beta1_power_o),.beta2_power_o(primitive_beta2_power_o));
  always_ff@(posedge clk)begin
    if(!rst_n)begin state_q<=0;active_address_q<=0;gradient_q<=0;done_o<=0;end
    else begin
      done_o<=0;
      if(load_i&&state_q==0)begin weight_mem[load_address_i]<=load_weight_i;
        first_mem[load_address_i]<=load_first_i;second_mem[load_address_i]<=load_second_i;
        beta1_power_mem[load_address_i]<=load_beta1_power_i;
        beta2_power_mem[load_address_i]<=load_beta2_power_i;end
      case(state_q)
        0:if(update_i)begin active_address_q<=update_address_i;gradient_q<=gradient_i;state_q<=1;end
        1:state_q<=2;
        2:begin weight_mem[active_address_q]<=primitive_weight_o;
          first_mem[active_address_q]<=primitive_first_o;second_mem[active_address_q]<=primitive_second_o;
          beta1_power_mem[active_address_q]<=primitive_beta1_power_o;
          beta2_power_mem[active_address_q]<=primitive_beta2_power_o;done_o<=1;state_q<=0;end
        default:state_q<=0;
      endcase
    end
  end
endmodule
`default_nettype wire
''',encoding="ascii")


def write_adaptive_pc_full_engine_rtl(
    path: Path, module: str, store_module: str
) -> None:
    """Emit real-dimension adaptive stores for all five inference-engine roles."""
    counts=(306,306,76305,73484,144386)
    instances=[]
    for role,count in enumerate(counts):
        instances.append(f'''  {store_module} #(.PARAMETERS({count}),.ADDRESS_WIDTH(18)) role_{role}(
    .clk,.rst_n,.load_i(load_i&&(role_i==3'd{role})),.load_address_i(load_address_i),
    .load_weight_i,.load_first_i,.load_second_i,.load_beta1_power_i,.load_beta2_power_i,
    .update_i(update_i&&(role_i==3'd{role})),.update_address_i(update_address_i),.gradient_i,
    .beta1_i,.beta2_i,.learning_rate_i,.epsilon_i,.read_address_i,
    .read_weight_o(role_weight[{role}]),.read_first_o(role_first[{role}]),
    .read_second_o(role_second[{role}]),.read_beta1_power_o(role_power1[{role}]),
    .read_beta2_power_o(role_power2[{role}]),.busy_o(role_busy[{role}]),.done_o(role_done[{role}]));''')
    path.write_text(f'''`timescale 1ns/1ps
`default_nettype none
module {module}(
  input logic clk,input logic rst_n,input logic[2:0]role_i,
  input logic load_i,input logic[17:0]load_address_i,
  input logic signed[63:0]load_weight_i,load_first_i,input logic[63:0]load_second_i,
  input logic[31:0]load_beta1_power_i,load_beta2_power_i,
  input logic update_i,input logic[17:0]update_address_i,input logic signed[47:0]gradient_i,
  input logic[31:0]beta1_i,beta2_i,input logic signed[31:0]learning_rate_i,input logic[31:0]epsilon_i,
  input logic[17:0]read_address_i,
  output logic signed[63:0]read_weight_o,read_first_o,output logic[63:0]read_second_o,
  output logic[31:0]read_beta1_power_o,read_beta2_power_o,output logic busy_o,done_o
);
  logic signed[63:0]role_weight[0:4],role_first[0:4];logic[63:0]role_second[0:4];
  logic[31:0]role_power1[0:4],role_power2[0:4];logic role_busy[0:4],role_done[0:4];
{chr(10).join(instances)}
  always_comb begin
    if(role_i<5)begin read_weight_o=role_weight[role_i];read_first_o=role_first[role_i];
      read_second_o=role_second[role_i];read_beta1_power_o=role_power1[role_i];
      read_beta2_power_o=role_power2[role_i];busy_o=role_busy[role_i];done_o=role_done[role_i];end
    else begin read_weight_o=0;read_first_o=0;read_second_o=0;read_beta1_power_o=0;
      read_beta2_power_o=0;busy_o=0;done_o=0;end
  end
endmodule
`default_nettype wire
''',encoding="ascii")


def write_adaptive_pc_full_engine_test(
    path: Path, module: str, memory_dir: Path, capture_path: Path | None = None
) -> None:
    """Exercise every adaptive state location in the real five-role topology."""
    counts=(306,306,76305,73484,144386);total=sum(counts)
    frac_bits,beta_frac_bits=20,30
    beta1=round(.9*(1<<beta_frac_bits));beta2=round(.999*(1<<beta_frac_bits))
    learning_rate=round(3e-4*(1<<frac_bits));epsilon=1
    initial_values: list[int] = []
    gradient_values: list[int] = []
    captured_mode=capture_path is not None
    if capture_path is not None:
        with np.load(capture_path,allow_pickle=False) as source:
            capture={name:np.asarray(source[name]) for name in source.files}

        def captured_role(prefixes: tuple[str,...]) -> tuple[list[int],list[int]]:
            weights: list[int]=[];gradients: list[int]=[]
            for prefix in prefixes:
                index=0
                while f"{prefix}_parameter_{index}_pre" in capture:
                    parameter=np.asarray(capture[f"{prefix}_parameter_{index}_pre"],dtype=np.float64).reshape(-1)
                    gradient=np.asarray(capture[f"{prefix}_gradient_{index}"],dtype=np.float64).reshape(-1)
                    weights.extend(np.rint(parameter*(1<<frac_bits)).astype(np.int64).tolist())
                    gradients.extend(np.rint(gradient*(1<<frac_bits)).astype(np.int64).tolist())
                    index+=1
            return weights,gradients

        identity=np.eye(17,dtype=np.float64).reshape(-1).tolist()+[0.0]*17
        identity_q=np.rint(np.asarray(identity)*(1<<frac_bits)).astype(np.int64).tolist()
        for weights,gradients in (
            (identity_q,[0]*306),(identity_q,[0]*306),
            captured_role(("transition",)),captured_role(("policy",)),captured_role(("g0","g1")),
        ):
            initial_values.extend(weights);gradient_values.extend(gradients)
        if len(initial_values)!=total or len(gradient_values)!=total:
            raise ValueError(
                f"captured adaptive topology mismatch: {len(initial_values)} states, expected {total}"
            )
    else:
        for role,count in enumerate(counts):
            for index in range(count):
                initial_values.append(((index%257)-128)*1024)
                gradient=(((index*17+role*13)%511)-255)*4096
                gradient_values.append(4096 if gradient==0 else gradient)

    expected=[[],[],[],[],[]]
    for weight,gradient in zip(initial_values,gradient_values,strict=True):
            state=_adaptive_pc_fixed_step((weight,0,0,1<<beta_frac_bits,1<<beta_frac_bits),gradient,
                beta1=beta1,beta2=beta2,learning_rate=learning_rate,epsilon=epsilon,
                frac_bits=frac_bits,beta_frac_bits=beta_frac_bits)
            for values,value in zip(expected,state,strict=True):values.append(value)
    memory_dir.mkdir(parents=True,exist_ok=True)
    widths=(64,48,64,64,64,32,32)
    names=("initial","gradient","weight","first","second","power1","power2")
    all_values=(initial_values,gradient_values,*expected)
    paths=[]
    for name,width,values in zip(names,widths,all_values,strict=True):
        target=(memory_dir/f"full_engine_expected_{name}.mem").resolve();mask=(1<<width)-1
        target.write_text("".join(f"{value&mask:0{width//4}x}\n" for value in values),encoding="ascii")
        paths.append(target)
    path.write_text(f'''`timescale 1ns/1ps
module tb_{module};
  localparam integer TOTAL={total};logic clk=0,rst_n=0,load_i=0,update_i=0;always #1 clk=~clk;
  logic[2:0]role_i;logic[17:0]load_address_i,update_address_i,read_address_i;
  logic signed[63:0]load_weight_i,load_first_i=0,read_weight_o,read_first_o;
  logic[63:0]load_second_i=0,read_second_o;logic[31:0]load_beta1_power_i=32'd{1<<beta_frac_bits};
  logic[31:0]load_beta2_power_i=32'd{1<<beta_frac_bits},read_beta1_power_o,read_beta2_power_o;
  logic signed[47:0]gradient_i;logic[31:0]beta1_i=32'd{beta1},beta2_i=32'd{beta2};
  logic signed[31:0]learning_rate_i=32'sd{learning_rate};logic[31:0]epsilon_i=1;logic busy_o,done_o;
  logic signed[63:0]initial_weight[0:TOTAL-1];logic signed[47:0]captured_gradient[0:TOTAL-1];
  logic signed[63:0]expected_weight[0:TOTAL-1],expected_first[0:TOTAL-1];
  logic[63:0]expected_second[0:TOTAL-1];logic[31:0]expected_power1[0:TOTAL-1],expected_power2[0:TOTAL-1];
  integer role,index,offset,count;{module} dut(.*);
  initial begin
    $readmemh("{paths[0]}",initial_weight);$readmemh("{paths[1]}",captured_gradient);
    $readmemh("{paths[2]}",expected_weight);$readmemh("{paths[3]}",expected_first);
    $readmemh("{paths[4]}",expected_second);$readmemh("{paths[5]}",expected_power1);
    $readmemh("{paths[6]}",expected_power2);repeat(2)@(negedge clk);rst_n=1;offset=0;
    for(role=0;role<5;role=role+1)begin
      case(role)0:count=306;1:count=306;2:count=76305;3:count=73484;default:count=144386;endcase
      role_i=role;
      for(index=0;index<count;index=index+1)begin
        load_address_i=index;load_weight_i=initial_weight[offset+index];load_i=1;@(negedge clk);load_i=0;
        gradient_i=captured_gradient[offset+index];
        update_address_i=index;update_i=1;@(negedge clk);update_i=0;wait(done_o);@(negedge clk);
        read_address_i=index;#1;
        if(read_weight_o!==expected_weight[offset+index])$fatal(1,"role %0d weight %0d",role,index);
        if(read_first_o!==expected_first[offset+index])$fatal(1,"role %0d first %0d",role,index);
        if(read_second_o!==expected_second[offset+index])$fatal(1,"role %0d second %0d",role,index);
        if(read_beta1_power_o!==expected_power1[offset+index])$fatal(1,"role %0d p1 %0d",role,index);
        if(read_beta2_power_o!==expected_power2[offset+index])$fatal(1,"role %0d p2 %0d",role,index);
      end
      offset=offset+count;
    end
    $display("PASS tb_{module} (294787 real-dimension adaptive states{', captured PC gradients' if captured_mode else ''})");$finish;
  end
endmodule
''',encoding="ascii")


def write_adaptive_pc_trainable_mlp_rtl(
    path: Path, module: str, synapse_module: str
) -> None:
    """Emit a 256-hidden-layer MLP whose forward and update paths share weights."""
    path.write_text(f'''`timescale 1ns/1ps
`default_nettype none
module {module} #(
  parameter integer INPUTS=23,parameter integer OUTPUTS=17,parameter integer HIDDEN=256,
  parameter integer PARAMETERS=HIDDEN*INPUTS+HIDDEN+HIDDEN*HIDDEN+HIDDEN+OUTPUTS*HIDDEN+OUTPUTS,
  parameter integer ADDRESS_WIDTH=$clog2(PARAMETERS),parameter integer FRAC_BITS=20
)(
  input logic clk,input logic rst_n,input logic start_i,
  input logic signed[INPUTS*64-1:0]input_q_i,output logic done_o,
  output logic signed[OUTPUTS*64-1:0]output_q_o,
  input logic load_i,input logic[ADDRESS_WIDTH-1:0]load_address_i,
  input logic signed[63:0]load_weight_i,load_first_i,input logic[63:0]load_second_i,
  input logic[31:0]load_beta1_power_i,load_beta2_power_i,
  input logic update_i,input logic[ADDRESS_WIDTH-1:0]update_address_i,
  input logic signed[47:0]gradient_i,input logic[31:0]beta1_i,beta2_i,
  input logic signed[31:0]learning_rate_i,input logic[31:0]epsilon_i,
  output logic busy_o,update_done_o
);
  localparam integer W0=0,B0=HIDDEN*INPUTS,W1=B0+HIDDEN,B1=W1+HIDDEN*HIDDEN;
  localparam integer W2=B1+HIDDEN,B2=W2+OUTPUTS*HIDDEN;
  typedef enum logic[2:0]{{IDLE,L0,L1,L2,UWAIT,UAPPLY}} state_t;state_t state_q;
  logic signed[63:0]weight_mem[0:PARAMETERS-1],first_mem[0:PARAMETERS-1];
  logic[63:0]second_mem[0:PARAMETERS-1];logic[31:0]power1_mem[0:PARAMETERS-1],power2_mem[0:PARAMETERS-1];
  logic signed[63:0]hidden0[0:HIDDEN-1],hidden1[0:HIDDEN-1],result[0:OUTPUTS-1];
  integer row_q,col_q;logic signed[127:0]accum_q;logic[ADDRESS_WIDTH-1:0]active_address_q;
  logic signed[47:0]gradient_q;logic primitive_load,primitive_update;
  logic signed[63:0]primitive_weight,primitive_first;logic[63:0]primitive_second;
  logic[31:0]primitive_power1,primitive_power2;
  logic signed[63:0]source_q,current_weight,q_product;logic signed[127:0]sum_q;
  function automatic logic signed[63:0]qmul(input logic signed[63:0]a,input logic signed[63:0]b);
    logic signed[127:0]wide;begin wide=a*b;qmul=wide>>>FRAC_BITS;end
  endfunction
  always_comb begin
    source_q=0;current_weight=0;
    case(state_q)
      L0:begin source_q=$signed(input_q_i[col_q*64+:64]);current_weight=weight_mem[W0+row_q*INPUTS+col_q];end
      L1:begin source_q=hidden0[col_q];current_weight=weight_mem[W1+row_q*HIDDEN+col_q];end
      L2:begin source_q=hidden1[col_q];current_weight=weight_mem[W2+row_q*HIDDEN+col_q];end
      default:begin source_q=0;current_weight=0;end
    endcase
    q_product=qmul(source_q,current_weight);sum_q=accum_q+q_product;
  end
  generate for(genvar o=0;o<OUTPUTS;o++)assign output_q_o[o*64+:64]=result[o];endgenerate
  assign primitive_load=(state_q==IDLE)&&update_i;assign primitive_update=(state_q==UWAIT);
  assign busy_o=(state_q!=IDLE);
  {synapse_module} arithmetic(.clk,.rst_n,.load_i(primitive_load),.update_i(primitive_update),
    .weight_i(weight_mem[update_address_i]),.first_i(first_mem[update_address_i]),
    .second_i(second_mem[update_address_i]),.beta1_power_i(power1_mem[update_address_i]),
    .beta2_power_i(power2_mem[update_address_i]),.gradient_i(gradient_q),
    .beta1_i,.beta2_i,.learning_rate_i,.epsilon_i,.weight_o(primitive_weight),
    .first_o(primitive_first),.second_o(primitive_second),
    .beta1_power_o(primitive_power1),.beta2_power_o(primitive_power2));
  always_ff@(posedge clk)begin
    if(!rst_n)begin state_q<=IDLE;row_q<=0;col_q<=0;accum_q<=0;done_o<=0;update_done_o<=0;end
    else begin done_o<=0;update_done_o<=0;
      if(load_i&&state_q==IDLE)begin weight_mem[load_address_i]<=load_weight_i;
        first_mem[load_address_i]<=load_first_i;second_mem[load_address_i]<=load_second_i;
        power1_mem[load_address_i]<=load_beta1_power_i;power2_mem[load_address_i]<=load_beta2_power_i;end
      case(state_q)
        IDLE:begin
          if(start_i)begin row_q<=0;col_q<=0;accum_q<=$signed(weight_mem[B0]);state_q<=L0;end
          else if(update_i)begin active_address_q<=update_address_i;gradient_q<=gradient_i;state_q<=UWAIT;end
        end
        L0:if(col_q==INPUTS-1)begin hidden0[row_q]<=sum_q[63]?0:sum_q[63:0];col_q<=0;
          if(row_q==HIDDEN-1)begin row_q<=0;accum_q<=$signed(weight_mem[B1]);state_q<=L1;end
          else begin row_q<=row_q+1;accum_q<=$signed(weight_mem[B0+row_q+1]);end end
          else begin col_q<=col_q+1;accum_q<=sum_q;end
        L1:if(col_q==HIDDEN-1)begin hidden1[row_q]<=sum_q[63]?0:sum_q[63:0];col_q<=0;
          if(row_q==HIDDEN-1)begin row_q<=0;accum_q<=$signed(weight_mem[B2]);state_q<=L2;end
          else begin row_q<=row_q+1;accum_q<=$signed(weight_mem[B1+row_q+1]);end end
          else begin col_q<=col_q+1;accum_q<=sum_q;end
        L2:if(col_q==HIDDEN-1)begin result[row_q]<=sum_q[63:0];col_q<=0;
          if(row_q==OUTPUTS-1)begin row_q<=0;state_q<=IDLE;done_o<=1;end
          else begin row_q<=row_q+1;accum_q<=$signed(weight_mem[B2+row_q+1]);end end
          else begin col_q<=col_q+1;accum_q<=sum_q;end
        UWAIT:state_q<=UAPPLY;
        UAPPLY:begin weight_mem[active_address_q]<=primitive_weight;first_mem[active_address_q]<=primitive_first;
          second_mem[active_address_q]<=primitive_second;power1_mem[active_address_q]<=primitive_power1;
          power2_mem[active_address_q]<=primitive_power2;state_q<=IDLE;update_done_o<=1;end
        default:state_q<=IDLE;
      endcase
    end
  end
endmodule
`default_nettype wire
''',encoding="ascii")


def write_adaptive_pc_transition_tick_test(
    path: Path,module: str,capture_path: Path,memory_dir: Path
) -> None:
    """Verify prediction -> captured PC update -> next prediction in shared RTL state."""
    with np.load(capture_path,allow_pickle=False) as source:
        data={name:np.asarray(source[name]) for name in source.files}
    frac=20;scale=1<<frac
    arrays=[];gradients=[];index=0
    while f"transition_parameter_{index}_pre" in data:
        arrays.append(data[f"transition_parameter_{index}_pre"].reshape(-1))
        gradients.append(data[f"transition_gradient_{index}"].reshape(-1));index+=1
    weight=np.rint(np.concatenate(arrays)*scale).astype(np.int64)
    gradient=np.rint(np.concatenate(gradients)*scale).astype(np.int64)
    beta1=round(.9*(1<<30));beta2=round(.999*(1<<30));lr=round(3e-4*scale)
    post=np.asarray([_adaptive_pc_fixed_step((int(w),0,0,1<<30,1<<30),int(g),
        beta1=beta1,beta2=beta2,learning_rate=lr,epsilon=1)[0]
        for w,g in zip(weight,gradient,strict=True)],dtype=np.int64)
    sample=np.rint(data["transition_input_batch"][0]*scale).astype(np.int64)
    def forward(flat: np.ndarray) -> np.ndarray:
        offset=0
        w0=flat[offset:offset+256*23].reshape(256,23);offset+=256*23
        b0=flat[offset:offset+256];offset+=256
        w1=flat[offset:offset+256*256].reshape(256,256);offset+=256*256
        b1=flat[offset:offset+256];offset+=256
        w2=flat[offset:offset+17*256].reshape(17,256);offset+=17*256
        b2=flat[offset:offset+17]
        def layer(w: np.ndarray,b: np.ndarray,x: np.ndarray,relu: bool) -> np.ndarray:
            y=np.asarray([int(b[r])+sum((int(w[r,c])*int(x[c]))>>frac for c in range(x.size)) for r in range(w.shape[0])],dtype=np.int64)
            return np.maximum(y,0) if relu else y
        return layer(w2,b2,layer(w1,b1,layer(w0,b0,sample,True),True),False)
    before,after=forward(weight),forward(post)
    memory_dir.mkdir(parents=True,exist_ok=True)
    vectors=(("weight",64,weight),("gradient",48,gradient),("input",64,sample),("before",64,before),("after",64,after))
    paths={}
    for name,width,values in vectors:
        target=(memory_dir/f"transition_tick_{name}.mem").resolve();mask=(1<<width)-1
        target.write_text("".join(f"{int(v)&mask:0{width//4}x}\n" for v in values),encoding="ascii");paths[name]=target
    path.write_text(f'''`timescale 1ns/1ps
module tb_{module};localparam integer PARAMETERS=76305;logic clk=0,rst_n=0,start_i=0,done_o;
  logic signed[1471:0]input_q_i;logic signed[1087:0]output_q_o;logic load_i=0,update_i=0;
  logic[16:0]load_address_i,update_address_i;logic signed[63:0]load_weight_i,load_first_i=0;
  logic[63:0]load_second_i=0;logic[31:0]load_beta1_power_i=32'd{1<<30},load_beta2_power_i=32'd{1<<30};
  logic signed[47:0]gradient_i;logic[31:0]beta1_i=32'd{beta1},beta2_i=32'd{beta2};
  logic signed[31:0]learning_rate_i=32'sd{lr};logic[31:0]epsilon_i=1;logic busy_o,update_done_o;
  logic signed[63:0]weights[0:PARAMETERS-1],inputs[0:22],expected_before[0:16],expected_after[0:16];
  logic signed[47:0]gradients[0:PARAMETERS-1];integer i;always #1 clk=~clk;{module} dut(.*);
  task run_and_check(input integer phase);begin start_i=1;@(negedge clk);start_i=0;wait(done_o);@(negedge clk);
    for(i=0;i<17;i=i+1)if($signed(output_q_o[i*64+:64])!==(phase==0?expected_before[i]:expected_after[i]))$fatal(1,"phase %0d output %0d",phase,i);end endtask
  initial begin $readmemh("{paths['weight']}",weights);$readmemh("{paths['gradient']}",gradients);
    $readmemh("{paths['input']}",inputs);$readmemh("{paths['before']}",expected_before);$readmemh("{paths['after']}",expected_after);
    for(i=0;i<23;i=i+1)input_q_i[i*64+:64]=inputs[i];repeat(2)@(negedge clk);rst_n=1;
    for(i=0;i<PARAMETERS;i=i+1)begin load_address_i=i;load_weight_i=weights[i];load_i=1;@(negedge clk);load_i=0;end
    run_and_check(0);
    for(i=0;i<PARAMETERS;i=i+1)begin update_address_i=i;gradient_i=gradients[i];update_i=1;@(negedge clk);update_i=0;wait(update_done_o);@(negedge clk);end
    run_and_check(1);$display("PASS tb_{module} (shared-state prediction/update/prediction)");$finish;end
endmodule
''',encoding="ascii")


def write_adaptive_pc_role_tick_test(
    path: Path,module: str,capture_path: Path,memory_dir: Path,*,
    role: str,input_key: str,inputs: int,outputs: int,parameter_arrays: int
) -> None:
    """Generate the shared-state tick audit for policy or one G network."""
    with np.load(capture_path,allow_pickle=False) as source:
        data={name:np.asarray(source[name]) for name in source.files}
    frac=20;scale=1<<frac
    weight=np.rint(np.concatenate([data[f"{role}_parameter_{i}_pre"].reshape(-1)
        for i in range(parameter_arrays)])*scale).astype(np.int64)
    gradient=np.rint(np.concatenate([data[f"{role}_gradient_{i}"].reshape(-1)
        for i in range(parameter_arrays)])*scale).astype(np.int64)
    beta1=round(.9*(1<<30));beta2=round(.999*(1<<30));lr=round(3e-4*scale)
    post=np.asarray([_adaptive_pc_fixed_step((int(w),0,0,1<<30,1<<30),int(g),
        beta1=beta1,beta2=beta2,learning_rate=lr,epsilon=1)[0]
        for w,g in zip(weight,gradient,strict=True)],dtype=np.int64)
    sample=np.rint(data[input_key][0]*scale).astype(np.int64)
    parameters=256*inputs+256+256*256+256+outputs*256+outputs
    if weight.size!=parameters:
        raise ValueError(f"{role} captured {weight.size} parameters, expected {parameters}")
    def forward(flat: np.ndarray) -> np.ndarray:
        offset=0;w0=flat[offset:offset+256*inputs].reshape(256,inputs);offset+=256*inputs
        b0=flat[offset:offset+256];offset+=256;w1=flat[offset:offset+256*256].reshape(256,256);offset+=256*256
        b1=flat[offset:offset+256];offset+=256;w2=flat[offset:offset+outputs*256].reshape(outputs,256);offset+=outputs*256
        b2=flat[offset:offset+outputs]
        def layer(w: np.ndarray,b: np.ndarray,x: np.ndarray,relu: bool) -> np.ndarray:
            y=np.asarray([int(b[r])+sum((int(w[r,c])*int(x[c]))>>frac for c in range(x.size)) for r in range(w.shape[0])],dtype=np.int64)
            return np.maximum(y,0) if relu else y
        return layer(w2,b2,layer(w1,b1,layer(w0,b0,sample,True),True),False)
    before,after=forward(weight),forward(post);memory_dir.mkdir(parents=True,exist_ok=True)
    vectors=(("weight",64,weight),("gradient",48,gradient),("input",64,sample),("before",64,before),("after",64,after));paths={}
    for name,width,values in vectors:
        target=(memory_dir/f"{role}_tick_{name}.mem").resolve();mask=(1<<width)-1
        target.write_text("".join(f"{int(v)&mask:0{width//4}x}\n" for v in values),encoding="ascii");paths[name]=target
    address_width=max(1,(parameters-1).bit_length())
    path.write_text(f'''`timescale 1ns/1ps
module tb_{module};localparam integer PARAMETERS={parameters};logic clk=0,rst_n=0,start_i=0,done_o;
  logic signed[{inputs*64-1}:0]input_q_i;logic signed[{outputs*64-1}:0]output_q_o;logic load_i=0,update_i=0;
  logic[{address_width-1}:0]load_address_i,update_address_i;logic signed[63:0]load_weight_i,load_first_i=0;
  logic[63:0]load_second_i=0;logic[31:0]load_beta1_power_i=32'd{1<<30},load_beta2_power_i=32'd{1<<30};
  logic signed[47:0]gradient_i;logic[31:0]beta1_i=32'd{beta1},beta2_i=32'd{beta2};
  logic signed[31:0]learning_rate_i=32'sd{lr};logic[31:0]epsilon_i=1;logic busy_o,update_done_o;
  logic signed[63:0]weights[0:PARAMETERS-1],inputs_mem[0:{inputs-1}],expected_before[0:{outputs-1}],expected_after[0:{outputs-1}];
  logic signed[47:0]gradients[0:PARAMETERS-1];integer i;always #1 clk=~clk;
  {module} #(.INPUTS({inputs}),.OUTPUTS({outputs}),.PARAMETERS(PARAMETERS),.ADDRESS_WIDTH({address_width})) dut(.*);
  task run_and_check(input integer phase);begin start_i=1;@(negedge clk);start_i=0;wait(done_o);@(negedge clk);
    for(i=0;i<{outputs};i=i+1)if($signed(output_q_o[i*64+:64])!==(phase==0?expected_before[i]:expected_after[i]))$fatal(1,"phase %0d output %0d",phase,i);end endtask
  initial begin $readmemh("{paths['weight']}",weights);$readmemh("{paths['gradient']}",gradients);
    $readmemh("{paths['input']}",inputs_mem);$readmemh("{paths['before']}",expected_before);$readmemh("{paths['after']}",expected_after);
    for(i=0;i<{inputs};i=i+1)input_q_i[i*64+:64]=inputs_mem[i];repeat(2)@(negedge clk);rst_n=1;
    for(i=0;i<PARAMETERS;i=i+1)begin load_address_i=i;load_weight_i=weights[i];load_i=1;@(negedge clk);load_i=0;end
    run_and_check(0);for(i=0;i<PARAMETERS;i=i+1)begin update_address_i=i;gradient_i=gradients[i];update_i=1;
      @(negedge clk);update_i=0;wait(update_done_o);@(negedge clk);end
    run_and_check(1);$display("PASS tb_{module} ({role} shared-state prediction/update/prediction)");$finish;end
endmodule
''',encoding="ascii")

def main() -> int:
    if "--avg" in sys.argv:
        return run_avg_flow()
    parser = argparse.ArgumentParser(description="Generate RTL, equivalence testbenches, and run Verilator.", epilog="AVG: --avg tests, --avg transition --help, --avg session --help, or --avg pendulum --help.")
    legacy_help = argparse.SUPPRESS
    parser.add_argument("--artifact", type=Path, default=DEFAULT_ARTIFACT)
    parser.add_argument("--degree", type=int, default=4)
    parser.add_argument("--emit-local-core-role-rtl", action="store_true", help="Emit local neuron-core role RTL and compare it against reference RTL.")
    parser.add_argument("--module", default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--learn-mode", choices=["full", "bias-only", "none"], default="full")
    parser.add_argument("--physical-fixed-roles", default="auto", help="Comma-separated engine roles whose weights/biases synthesize as constants. Use 'auto' for fixed-G artifacts, or 'none' to disable.")
    parser.add_argument("--ticks", type=int, default=3)
    parser.add_argument("--skip-learn", action="store_true")
    parser.add_argument("--skip-verilator", action="store_true")
    parser.add_argument("--run-openlane", action="store_true")
    parser.add_argument("--prepare-openlane", action="store_true")
    parser.add_argument("--openlane-roles", default="all")
    parser.add_argument("--openlane-work-dir", type=Path, default=None)
    parser.add_argument("--openlane-run-tag", default=None)
    parser.add_argument("--openlane-cpus", type=int, default=4)
    parser.add_argument("--openlane-memory", default="16g")
    parser.add_argument("--openlane-timeout-min", type=int, default=30)
    parser.add_argument("--openlane-heuristic-diodes", action="store_true", help=legacy_help)
    parser.add_argument("--openlane-diode-on-ports", choices=["none", "in", "out", "both"], default="none", help=legacy_help)
    parser.add_argument("--openlane-grt-ant-iters", type=int, default=8, help=legacy_help)
    parser.add_argument("--openlane-grt-ant-margin", type=int, default=10, help=legacy_help)
    parser.add_argument("--openlane-core-util", type=int, default=6)
    parser.add_argument("--openlane-density", type=float, default=None)
    parser.add_argument("--prepare-role-parent", action="store_true")
    parser.add_argument("--run-role-parent", action="store_true")
    parser.add_argument("--role-local-parent", action="store_true", help="Expose one external access port group per role instead of a shared serialized parent bus.")
    parser.add_argument("--orfs-direct-droute-parent", action="store_true", help="After parent global routing, finish detailed route with openroad/orfs:latest and stream out GDS.")
    parser.add_argument("--role-macro-work-dir", type=Path, default=None, help="OpenLane work dir containing hardened whole-role runs.")
    parser.add_argument("--adaptive-pc-synapse-only", action="store_true", help="Generate and verify the fixed-point synapse-local w/m/v adaptive PC primitive.")
    parser.add_argument("--adaptive-pc-full-engine-only", action="store_true", help="Generate and verify all adaptive states at the real five-role Walker dimensions.")
    parser.add_argument("--adaptive-pc-update-capture", type=Path, default=None, help="Captured real PC update used by the full-engine adaptive RTL audit.")
    parser.add_argument("--adaptive-pc-transition-tick-only", action="store_true", help="Verify shared-state transition prediction, adaptive PC update, and next prediction.")
    parser.add_argument("--adaptive-pc-all-role-ticks-only", action="store_true", help="Verify shared-state prediction/update/prediction for transition, policy, and twin G.")
    args = parser.parse_args()
    if args.adaptive_pc_all_role_ticks_only:
        if args.adaptive_pc_update_capture is None:
            raise SystemExit("--adaptive-pc-all-role-ticks-only requires --adaptive-pc-update-capture")
        capture=args.adaptive_pc_update_capture
        capture=capture if capture.is_absolute() else ROOT/capture
        out_dir=args.out_dir or Path("runs/adaptive_pc_all_role_ticks_flow")
        out_dir=out_dir if out_dir.is_absolute() else ROOT/out_dir
        rtl_dir,tb_dir,memory_dir=out_dir/"generated",out_dir/"tb",out_dir/"mem"
        rtl_dir.mkdir(parents=True,exist_ok=True);tb_dir.mkdir(parents=True,exist_ok=True)
        synapse_module="adaptive_pc_synapse_q20";role_module="adaptive_pc_trainable_mlp_q20"
        synapse_rtl=rtl_dir/f"{synapse_module}.sv"
        write_adaptive_pc_synapse_rtl(synapse_rtl,synapse_module)
        specs=(
            ("transition","transition_input_batch",23,17,6),
            ("policy","observation_batch",17,6,6),
            ("g0","transition_input_batch",23,1,6),
            ("g1","transition_input_batch",23,1,6),
        )
        tests=[]
        for role,input_key,inputs,outputs,parameter_arrays in specs:
            module=f"{role_module}_{role}";role_rtl=rtl_dir/f"{module}.sv"
            tb=tb_dir/f"tb_{module}.sv"
            write_adaptive_pc_trainable_mlp_rtl(role_rtl,module,synapse_module)
            if role=="transition":
                write_adaptive_pc_transition_tick_test(tb,module,capture,memory_dir)
            else:
                write_adaptive_pc_role_tick_test(tb,module,capture,memory_dir,role=role,
                    input_key=input_key,inputs=inputs,outputs=outputs,parameter_arrays=parameter_arrays)
            tests.append((role,module,tb,role_rtl))
        if not args.skip_verilator:
            for role,module,tb,role_rtl in tests:
                env=os.environ.copy();env["VERILATOR_MDIR"]=str(out_dir/f"obj_{role}")
                run_verilator_test(
                    tb, f"tb_{module}", [rel(synapse_rtl), rel(role_rtl)], env=env
                )
        print(f"Adaptive all-role tick RTL: {rtl_dir}")
        return 0
    if args.adaptive_pc_transition_tick_only:
        if args.adaptive_pc_update_capture is None:
            raise SystemExit("--adaptive-pc-transition-tick-only requires --adaptive-pc-update-capture")
        capture=args.adaptive_pc_update_capture
        capture=capture if capture.is_absolute() else ROOT/capture
        out_dir=args.out_dir or Path("runs/adaptive_pc_transition_tick_flow")
        out_dir=out_dir if out_dir.is_absolute() else ROOT/out_dir
        rtl_dir,tb_dir,memory_dir=out_dir/"generated",out_dir/"tb",out_dir/"mem"
        rtl_dir.mkdir(parents=True,exist_ok=True);tb_dir.mkdir(parents=True,exist_ok=True)
        synapse_module="adaptive_pc_synapse_q20";role_module="adaptive_pc_trainable_transition_q20"
        synapse_rtl=rtl_dir/f"{synapse_module}.sv";role_rtl=rtl_dir/f"{role_module}.sv"
        tb=tb_dir/f"tb_{role_module}.sv"
        write_adaptive_pc_synapse_rtl(synapse_rtl,synapse_module)
        write_adaptive_pc_trainable_mlp_rtl(role_rtl,role_module,synapse_module)
        write_adaptive_pc_transition_tick_test(tb,role_module,capture,memory_dir)
        if not args.skip_verilator:
            env=os.environ.copy();env["VERILATOR_MDIR"]=str(out_dir/"obj")
            run_verilator_test(
                tb,
                f"tb_{role_module}",
                [rel(synapse_rtl), rel(role_rtl)],
                env=env,
            )
        print(f"Adaptive transition tick RTL: {role_rtl}")
        return 0
    if args.adaptive_pc_full_engine_only:
        out_dir=args.out_dir or Path("runs/adaptive_pc_full_engine_flow")
        out_dir=out_dir if out_dir.is_absolute() else ROOT/out_dir
        rtl_dir,tb_dir,memory_dir=out_dir/"generated",out_dir/"tb",out_dir/"mem"
        rtl_dir.mkdir(parents=True,exist_ok=True);tb_dir.mkdir(parents=True,exist_ok=True)
        synapse_module="adaptive_pc_synapse_q20";store_module="adaptive_pc_role_store_q20"
        engine_module="adaptive_pc_full_five_role_q20"
        synapse_rtl=rtl_dir/f"{synapse_module}.sv";store_rtl=rtl_dir/f"{store_module}.sv"
        engine_rtl=rtl_dir/f"{engine_module}.sv";tb=tb_dir/f"tb_{engine_module}.sv"
        write_adaptive_pc_synapse_rtl(synapse_rtl,synapse_module)
        write_adaptive_pc_role_store_rtl(store_rtl,store_module,synapse_module)
        write_adaptive_pc_full_engine_rtl(engine_rtl,engine_module,store_module)
        capture=(
            args.adaptive_pc_update_capture
            if args.adaptive_pc_update_capture is None or args.adaptive_pc_update_capture.is_absolute()
            else ROOT/args.adaptive_pc_update_capture
        )
        write_adaptive_pc_full_engine_test(tb,engine_module,memory_dir,capture)
        if not args.skip_verilator:
            env=os.environ.copy();env["VERILATOR_MDIR"]=str(out_dir/"obj")
            run_verilator_test(
                tb,
                f"tb_{engine_module}",
                [rel(synapse_rtl), rel(store_rtl), rel(engine_rtl)],
                env=env,
            )
        print(f"Adaptive full five-role RTL: {engine_rtl}")
        return 0
    if args.adaptive_pc_synapse_only:
        out_dir=args.out_dir or Path("runs/adaptive_pc_synapse_flow")
        out_dir=out_dir if out_dir.is_absolute() else ROOT/out_dir
        rtl_dir,tb_dir=out_dir/"generated",out_dir/"tb"
        rtl_dir.mkdir(parents=True,exist_ok=True);tb_dir.mkdir(parents=True,exist_ok=True)
        module="adaptive_pc_synapse_q20"
        rtl,tb=rtl_dir/f"{module}.sv",tb_dir/f"tb_{module}.sv"
        neuron_module="adaptive_pc_neuron_q20"
        neuron_rtl,neuron_tb=rtl_dir/f"{neuron_module}.sv",tb_dir/f"tb_{neuron_module}.sv"
        engine_module="adaptive_pc_five_role_update_q20"
        engine_rtl,engine_tb=rtl_dir/f"{engine_module}.sv",tb_dir/f"tb_{engine_module}.sv"
        write_adaptive_pc_synapse_rtl(rtl,module)
        write_adaptive_pc_synapse_test(tb,module)
        write_adaptive_pc_neuron_rtl(neuron_rtl,neuron_module,module)
        write_adaptive_pc_neuron_test(neuron_tb,neuron_module)
        write_adaptive_pc_five_role_rtl(engine_rtl,engine_module,neuron_module)
        write_adaptive_pc_five_role_test(engine_tb,engine_module)
        if not args.skip_verilator:
            env=os.environ.copy();env["VERILATOR_MDIR"]=str(out_dir/"obj")
            run_verilator_test(tb, f"tb_{module}", [rel(rtl)], env=env)
            env["VERILATOR_MDIR"]=str(out_dir/"obj_neuron")
            run_verilator_test(
                neuron_tb,
                f"tb_{neuron_module}",
                [rel(rtl), rel(neuron_rtl)],
                env=env,
            )
            env["VERILATOR_MDIR"]=str(out_dir/"obj_engine")
            run_verilator_test(
                engine_tb,
                f"tb_{engine_module}",
                [rel(rtl), rel(neuron_rtl), rel(engine_rtl)],
                env=env,
            )
        print(f"Adaptive PC synapse RTL: {rtl}")
        print(f"Adaptive PC neuron RTL:  {neuron_rtl}")
        print(f"Adaptive five-role RTL:  {engine_rtl}")
        return 0
    if args.prepare_openlane or args.run_openlane or args.prepare_role_parent or args.run_role_parent:
        args.emit_local_core_role_rtl = True
    artifact = args.artifact if args.artifact.is_absolute() else ROOT / args.artifact
    if not artifact.exists():
        raise SystemExit(f"artifact not found: {artifact}")

    meta = artifact_meta(artifact)
    task_name = sv_ident(str(meta.get("task_name", "artifact_engine")))
    module = sv_ident(args.module or f"{task_name}_engine_local_q4_10")
    out_dir = args.out_dir if args.out_dir is not None else Path("runs") / f"{module}_flow"
    out_dir = out_dir if out_dir.is_absolute() else ROOT / out_dir
    rtl_dir = out_dir / "generated"
    tb_dir = out_dir / "tb"

    keys = artifact_keys(artifact)
    hidden = int(meta["hidden"])
    kernels = artifact_engine_kernels(meta)
    fixed_roles = physical_fixed_roles(meta, args.physical_fixed_roles)
    unknown_fixed = sorted(fixed_roles - set(kernels))
    if unknown_fixed:
        raise SystemExit(f"--physical-fixed-roles contains roles not in artifact: {', '.join(unknown_fixed)}")
    blocks: list[tuple[str, str, dict[str, object]]] = []
    local_core_blocks: list[tuple[str, str, dict[str, object]]] = []
    local_core_sources: list[Path] = []
    for kernel in kernels:
        block_module = sv_ident(f"{module}_{kernel}")
        topology_json = out_dir / f"{block_module}_topology.json"
        topology_md = out_dir / f"{block_module}_topology.md"
        role_spec = meta.get("roles", {}).get(kernel, {}) if isinstance(meta.get("roles"), dict) else {}
        role_networks = int(role_spec.get("networks", 1)) if isinstance(role_spec, dict) else 1
        role_artifact = artifact if f"{kernel}_W0" in keys else None
        role_widths = (
            None
            if role_artifact is not None
            else kernel_widths(kernel, hidden, meta)
        )
        role_manifest = write_topology_manifest(
            artifact=role_artifact,
            kernel=kernel if role_artifact is not None else None,
            widths=role_widths,
            degree=args.degree,
            networks=role_networks,
            out_json=topology_json,
            out_md=topology_md,
        )
        role_is_fixed = kernel in fixed_roles
        role_learn_mode = "none" if role_is_fixed else args.learn_mode
        rtl_dir.mkdir(parents=True, exist_ok=True)
        write_pkg(rtl_dir / f"{block_module}_pkg.sv", module=block_module, manifest=role_manifest)
        write_reference_role_rtl(rtl_dir / f"{block_module}.sv", module=block_module, manifest=role_manifest, learn_mode=role_learn_mode, frozen_params=role_is_fixed)

        tests = [(f"tb_{block_module}_equiv", False)]
        if not args.skip_learn and not role_is_fixed:
            tests.append((f"tb_{block_module}_learn_equiv", True))
        for tb_module, learn in tests:
            tb_sv = tb_dir / f"{tb_module}.sv"
            tb_sv.parent.mkdir(parents=True, exist_ok=True)
            write_tb(
                tb_sv,
                module=block_module,
                manifest=role_manifest,
                ticks=args.ticks,
                act_kind=1,
                gamma_q=102,
                alpha_q=102,
                learn=learn,
            )
            print(f"Wrote {tb_sv}")
            if not args.skip_verilator:
                env = os.environ.copy()
                env["VERILATOR_MDIR"] = str(out_dir / f"{tb_module}_obj")
                run_verilator_test(
                    tb_sv,
                    tb_module,
                    ["-I" + rel(rtl_dir), rel(rtl_dir / f"{block_module}.sv")],
                    env=env,
                )
        blocks.append((kernel, block_module, load_json(topology_json)))
        if args.emit_local_core_role_rtl:
            local_core_module_role = sv_ident(f"{block_module}_local_core")
            local_core_module_role_sv = rtl_dir / f"{local_core_module_role}.sv"
            write_local_core_role_rtl(local_core_module_role_sv, module=local_core_module_role, pkg_module=block_module, manifest=blocks[-1][2], learn_mode=role_learn_mode, frozen_params=role_is_fixed)
            local_core_blocks.append((kernel, local_core_module_role, blocks[-1][2]))
            local_core_sources.append(local_core_module_role_sv)
            local_core_tests = [(f"tb_{local_core_module_role}_equiv", False)]
            if not args.skip_learn and not role_is_fixed:
                local_core_tests.append((f"tb_{local_core_module_role}_learn_equiv", True))
            for tb_module, learn in local_core_tests:
                tb_sv = tb_dir / f"{tb_module}.sv"
                tb_sv.parent.mkdir(parents=True, exist_ok=True)
                write_tb(
                    tb_sv,
                    module=local_core_module_role,
                    manifest=blocks[-1][2],
                    ticks=args.ticks,
                    act_kind=1,
                    gamma_q=102,
                    alpha_q=102,
                    learn=learn,
                )
                print(f"Wrote {tb_sv}")
                if not args.skip_verilator:
                    env = os.environ.copy()
                    env["VERILATOR_MDIR"] = str(out_dir / f"{tb_module}_obj")
                    run_verilator_test(
                        tb_sv,
                        tb_module,
                        ["-I" + rel(rtl_dir), rel(local_core_module_role_sv)],
                        env=env,
                    )
            compare_tb = tb_dir / f"tb_{block_module}_vs_local_core_equiv.sv"
            compare_tb_module = f"tb_{block_module}_vs_local_core_equiv"
            write_role_compare_tb(compare_tb, ref_module=block_module, dut_module=local_core_module_role, tb_module=compare_tb_module, manifest=blocks[-1][2], ticks=args.ticks)
            if not args.skip_verilator:
                env = os.environ.copy()
                env["VERILATOR_MDIR"] = str(out_dir / f"{compare_tb_module}_obj")
                run_verilator_test(
                    compare_tb,
                    compare_tb_module,
                    [
                        "-I" + rel(rtl_dir),
                        rel(rtl_dir / f"{block_module}.sv"),
                        rel(local_core_module_role_sv),
                    ],
                    env=env,
                )
    engine_sv = rtl_dir / f"{module}.sv"
    write_engine_top(engine_sv, module=module, blocks=blocks)
    total_neurons = sum(int(block[2]["logical_neurons_total"]) for block in blocks)
    total_edges = sum(int(block[2]["active_edges_per_network"]) * int(block[2]["networks"]) for block in blocks)
    tb_sv = tb_dir / f"tb_{module}_engine_equiv.sv"
    tb_module = write_engine_equiv_tb(tb_sv, module=module, blocks=blocks, total_edges=total_edges, total_neurons=total_neurons, ticks=args.ticks)
    if not args.skip_verilator:
        env = os.environ.copy()
        env["VERILATOR_MDIR"] = str(out_dir / f"{tb_module}_obj")
        rtl_sources = [rel(rtl_dir / f"{block_module}.sv") for _, block_module, _ in blocks]
        run_verilator_test(
            tb_sv,
            tb_module,
            ["-I" + rel(rtl_dir), rel(engine_sv), *rtl_sources],
            env=env,
        )

    if args.emit_local_core_role_rtl:
        if len(local_core_blocks) != len(blocks):
            raise SystemExit("local-core engine compare requires local-core RTL for every role")
        local_core_engine_module = sv_ident(f"{module}_local_core")
        local_core_engine_sv = rtl_dir / f"{local_core_engine_module}.sv"
        write_engine_top(local_core_engine_sv, module=local_core_engine_module, blocks=local_core_blocks)
        compare_tb = tb_dir / f"tb_{module}_vs_local_core_engine_equiv.sv"
        compare_tb_module = f"tb_{module}_vs_local_core_engine_equiv"
        write_engine_compare_tb(compare_tb, ref_module=module, dut_module=local_core_engine_module, tb_module=compare_tb_module, blocks=blocks, total_edges=total_edges, total_neurons=total_neurons, ticks=args.ticks)
        if not args.skip_verilator:
            env = os.environ.copy()
            env["VERILATOR_MDIR"] = str(out_dir / f"{compare_tb_module}_obj")
            rtl_sources = [rtl_dir / f"{block_module}.sv" for _, block_module, _ in blocks]
            run_verilator_test(
                compare_tb,
                compare_tb_module,
                [
                    "-I" + rel(rtl_dir),
                    rel(engine_sv),
                    rel(local_core_engine_sv),
                    *[rel(path) for path in rtl_sources],
                    *[rel(path) for path in local_core_sources],
                ],
                env=env,
            )

    openlane_work_dir = args.openlane_work_dir or Path("/tmp") / f"ol_{module}_flow"
    openlane_run_tag = args.openlane_run_tag or f"{module}_route"

    role_dirs: dict[str, str] = {}
    if args.prepare_openlane or args.run_openlane:
        selected_roles = set(kernels if args.openlane_roles == "all" else [role.strip() for role in args.openlane_roles.split(",") if role.strip()])
        unknown_roles = sorted(selected_roles - set(kernels))
        if unknown_roles:
            raise SystemExit(f"--openlane-roles contains unknown roles: {', '.join(unknown_roles)}")
        openlane_blocks = local_core_blocks
        if len(openlane_blocks) != len(blocks):
            raise SystemExit("OpenLane requires local-core RTL for every role")
        openlane_lookup = {role: (block_module, manifest) for role, block_module, manifest in openlane_blocks}
        for role in kernels:
            if role not in selected_roles:
                continue
            prep_module, manifest = openlane_lookup[role]
            base_module = prep_module.removesuffix("_local_core")
            block_sv = rtl_dir / f"{prep_module}.sv"
            support_sv = [rtl_dir / f"{base_module}_pkg.sv"]
            role_dir = openlane_work_dir / "roles" / prep_module
            prepare_block_openlane(work_dir=role_dir, module=prep_module, block_sv=block_sv, support_sv=support_sv, role_name=role, manifest=manifest, clock_period=100.0, heuristic_diodes=args.openlane_heuristic_diodes, diode_on_ports=args.openlane_diode_on_ports, grt_ant_iters=args.openlane_grt_ant_iters, grt_ant_margin=args.openlane_grt_ant_margin, core_util=args.openlane_core_util, placement_density=args.openlane_density, extra_config={
                "SYNTH_NO_FLAT": True,
                "PL_RESIZER_DESIGN_OPTIMIZATIONS": True,
                "PL_RESIZER_TIMING_OPTIMIZATIONS": False,
                "GLB_RESIZER_DESIGN_OPTIMIZATIONS": True,
                "GLB_RESIZER_TIMING_OPTIMIZATIONS": False,
                "DRT_OPT_ITERS": 32,
            })
            role_dirs[role] = str(role_dir)
        openlane_work_dir.mkdir(parents=True, exist_ok=True)
        (openlane_work_dir / "hierarchy_manifest.json").write_text(
            json.dumps(
                {
                    "design_name": module,
                    "kind": "hierarchical_role_macro_plan",
                    "front_end": "artifact -> role RTL -> role/full-wrapper Verilator",
                    "physical_strategy": "harden each role first, then route the five-role parent wrapper",
                    "role_dirs": role_dirs,
                    "parent_wrapper": str(engine_sv),
                    "status": "role_openlane_dirs_prepared",
                },
                indent=2,
            )
            + "\n",
            encoding="ascii",
        )
    if args.run_openlane or args.prepare_role_parent or args.run_role_parent:
        for role, role_dir_text in role_dirs.items():
            role_dir = Path(role_dir_text)
            completed_gds = (
                role_dir
                / "runs"
                / f"{openlane_run_tag}_{role}"
                / "results"
                / "signoff"
                / f"{role_dir.name}.klayout.gds"
            )
            if completed_gds.exists():
                continue
            if args.run_openlane:
                run_openlane_docker(work_dir=role_dir, run_tag=f"{openlane_run_tag}_{role}", cpus=args.openlane_cpus, memory=args.openlane_memory, timeout_min=args.openlane_timeout_min)
        if args.prepare_role_parent or args.run_role_parent:
            role_macro_root = args.role_macro_work_dir or openlane_work_dir
            role_macro_root = role_macro_root if role_macro_root.is_absolute() else ROOT / role_macro_root
            macro_out_dir = out_dir / "role_macro_composition"
            target_parent_module = local_core_engine_module
            target_parent_engine_sv = local_core_engine_sv
            target_parent_blocks = local_core_blocks
            role_macro_manifest = write_role_macro_manifest(path=macro_out_dir / "role_macro_composition.json", module=target_parent_module, roles=kernels, role_root=role_macro_root, blocks=target_parent_blocks, engine_sv=target_parent_engine_sv)
            (macro_out_dir / "README.md").write_text(
                "\n".join(
                    [
                        "# Role Macro Composition",
                        "",
                        "This directory records the fast physical hierarchy:",
                        "",
                        "```text",
                        "whole role GDS/LEF -> five-role inference engine parent",
                        "```",
                        "",
                        f"Status: `{role_macro_manifest['status']}`",
                        "",
                    ]
                ),
                encoding="ascii",
            )
            role_macro_manifest = export_role_lefs(role_manifest=role_macro_manifest, out_dir=macro_out_dir, cpus=args.openlane_cpus, memory=args.openlane_memory)
            (macro_out_dir / "role_macro_composition.json").write_text(
                json.dumps(role_macro_manifest, indent=2) + "\n",
                encoding="ascii",
            )
            parent_dir = macro_out_dir / "engine_parent"
            prepare_role_macro_parent_openlane(work_dir=parent_dir, module=target_parent_module, rtl_dir=rtl_dir, engine_sv=target_parent_engine_sv, blocks=target_parent_blocks, role_manifest=role_macro_manifest, total_neurons=total_neurons, total_edges=total_edges, clock_period=100.0, rtl_style="sequential", heuristic_diodes=args.openlane_heuristic_diodes, diode_on_ports=args.openlane_diode_on_ports, grt_ant_iters=args.openlane_grt_ant_iters, grt_ant_margin=args.openlane_grt_ant_margin, core_util=args.openlane_core_util, placement_density=args.openlane_density, role_local_parent=args.role_local_parent)
            if args.run_role_parent:
                parent_run_tag = f"{openlane_run_tag}_role_macro_parent"
                parent_ok = run_openlane_docker(work_dir=parent_dir, run_tag=parent_run_tag, cpus=args.openlane_cpus, memory=args.openlane_memory, timeout_min=args.openlane_timeout_min, allow_failure=args.orfs_direct_droute_parent)
                if args.orfs_direct_droute_parent:
                    gds = run_orfs_direct_droute_parent(work_dir=parent_dir, run_tag=parent_run_tag, cpus=args.openlane_cpus, memory=args.openlane_memory, timeout_min=args.openlane_timeout_min)
                    print(f"ORFS direct-route parent GDS:     {gds}")

    print("Main local engine flow complete.")
    print(f"Engine RTL: {engine_sv}")
    print(f"Tests:      {tb_dir}")
    return 0



AVG_RTL = {
    'avg_action_path.sv': r'''// Synthesizable fixed-point nonlinear arithmetic; no real-valued system tasks.
// Range-reduced degree-12 exp polynomial, and tanh via exp(-2*abs(x)).
// The exact integer contract and float approximation errors are audited in
// avg_action_bridge.py. This arithmetic has not been physically optimized.
`timescale 1ns/1ps
package avg_action_math;
  import avg_fixed_pkg::*;
  localparam q_t LN2=64'sd195103586505167 >>> (48-F);
  function automatic q_t expq(input q_t x);
    integer k,shift;
    q_t r,p;
    logic [63:0] factorial;
    wide_t shifted;
    k=integer'(x/LN2);
    if(x<0 && x%LN2!=0)k=k-1;
    r=x-q_t'(k)*LN2;
    // Horner coefficients rounded independently to the value format.
    factorial=64'd479001600;
    p=q_t'((64'(ONE)+factorial/2)/factorial);
    for(integer n=11;n>=0;n=n-1)begin
      factorial=factorial/64'(n+1);
      p=addq(mulq(p,r),q_t'((64'(ONE)+factorial/2)/factorial));
    end
    if(k>=0)begin shifted=wide_t'(p)<<<k;return sat(shifted);end
    shift=-k;
    if(shift>=64)return 0;
    return q_t'((64'(p)+(64'd1<<(shift-1)))>>shift);
  endfunction
  function automatic q_t tanhq(input q_t z);
    q_t magnitude,e,t;
    magnitude=(z<0)?-z:z;
    // |1-tanh(16)| < 2.6e-14; explicit saturation is part of this contract.
    if(magnitude>=16*ONE)return (z<0)?-ONE:ONE;
    e=expq(-2*magnitude);
    t=divq(ONE-e,ONE+e);
    return (z<0)?-t:t;
  endfunction
  function automatic q_t logq(input q_t value);
    q_t m,t,t2,p,sum;
    integer k;
    m=value;k=0;
    if(value<=0)begin
`ifndef SYNTHESIS
      $error("log domain");
`endif
      return 0;
    end
    for(integer i=0;i<63;i=i+1)begin
      if(m>=2*ONE)begin m=m>>>1;k=k+1;end
      else if(m<ONE)begin m=m<<<1;k=k-1;end
    end
    t=divq(m-ONE,m+ONE);t2=mulq(t,t);p=t;sum=t;
    for(integer n=3;n<=25;n=n+2)begin p=mulq(p,t2);sum=addq(sum,p/q_t'(n));end
    return addq(2*sum,q_t'(k)*LN2);
  endfunction
endpackage

module avg_action_path #(parameter integer ACTIONS=6)(
  input logic clk,rst_n,forward_i,backward_i,
  input avg_fixed_pkg::q_t heads_i[2*ACTIONS],noise_i[ACTIONS],action_error_i[ACTIONS],
  input avg_fixed_pkg::q_t entropy_alpha_i,
  output logic done_o,
  output avg_fixed_pkg::q_t action_o[ACTIONS],head_error_o[2*ACTIONS],log_prob_o
);
  import avg_fixed_pkg::*;
  import avg_action_math::*;
  q_t scale[ACTIONS],scaled_noise[ACTIONS],z[ACTIONS],pre_tanh_error[ACTIONS];
  q_t scale_next[ACTIONS],offset_next[ACTIONS],z_next[ACTIONS],gz[ACTIONS];
  q_t log_terms[ACTIONS],e[ACTIONS],absz[ACTIONS],correction[ACTIONS];
  wide_t log_sum;
  localparam q_t LN2PI=64'sd517316404464619 >>> (48-F);
  logic context_valid,backward_valid;
  for(genvar i=0;i<ACTIONS;i=i+1)begin: lanes
    assign scale_next[i]=forward_i?expq(heads_i[ACTIONS+i]/2):64'sd0;
    assign offset_next[i]=mulq(scale_next[i],noise_i[i]);
    assign z_next[i]=addq(heads_i[i],offset_next[i]);
    assign gz[i]=backward_i?addq(mulq(action_error_i[i],ONE-mulq(action_o[i],action_o[i])),
                     mulq(2*entropy_alpha_i,action_o[i])):64'sd0;
    assign absz[i]=(z_next[i]<0)?-z_next[i]:z_next[i];
    assign e[i]=(!forward_i || absz[i]>=16*ONE)?64'sd0:expq(-2*absz[i]);
    assign correction[i]=forward_i?2*addq(LN2-absz[i],-logq(ONE+e[i])):64'sd0;
    assign log_terms[i]=addq(-mulq(ONE/2,addq(addq(mulq(noise_i[i],noise_i[i]),heads_i[ACTIONS+i]),LN2PI)),-correction[i]);
  end
  always_comb begin
    log_sum=0;
    for(integer i=0;i<ACTIONS;i=i+1)log_sum=log_sum+wide_t'(log_terms[i]);
  end
  always_ff @(posedge clk)begin
    if(!rst_n)begin
      done_o<=0;context_valid<=0;backward_valid<=0;log_prob_o<=0;
      for(integer i=0;i<ACTIONS;i=i+1)begin
        scale[i]<=0;scaled_noise[i]<=0;z[i]<=0;action_o[i]<=0;
        pre_tanh_error[i]<=0;head_error_o[i]<=0;head_error_o[ACTIONS+i]<=0;
      end
    end else begin
      done_o<=0;
      assert(!(forward_i&&backward_i))else $fatal(1,"Overlapping sample commands");
      if(forward_i)begin
        for(integer i=0;i<ACTIONS;i=i+1)begin
          assert(heads_i[ACTIONS+i]>=-20*ONE && heads_i[ACTIONS+i]<=2*ONE)
            else $fatal(1,"Sampling requires clamped log variance");
          scale[i]<=scale_next[i];scaled_noise[i]<=offset_next[i];z[i]<=z_next[i];
          action_o[i]<=tanhq(z_next[i]);
        end
        log_prob_o<=sat(log_sum);context_valid<=1;backward_valid<=0;done_o<=1;
      end else if(backward_i)begin
        assert(context_valid&&!backward_valid)else $fatal(1,"Sampling backward without fresh context");
        for(integer i=0;i<ACTIONS;i=i+1)begin
          pre_tanh_error[i]<=gz[i];head_error_o[i]<=gz[i];
          head_error_o[ACTIONS+i]<=addq(mulq(gz[i],mulq(ONE/2,scaled_noise[i])),-mulq(ONE/2,entropy_alpha_i));
        end
        backward_valid<=1;done_o<=1;
      end
    end
  end
endmodule
''',
    'avg_actor_critic_action.sv': r'''// Connected -Q policy-gradient component. Standard-normal noise is supplied;
// critic parameters never learn here. Entropy/TD/scaler/full AVG are not here.
`timescale 1ns/1ps
module avg_actor_critic_action #(
  parameter integer OBS=17,ACTIONS=6,HIDDEN=3
)(
  input logic clk,rst_n,cfg_we,cfg_role,
  input integer cfg_layer,cfg_neuron,cfg_index,
  input avg_fixed_pkg::q_t cfg_value,
  input logic forward_i,propagate_i,learn_i,
  input avg_fixed_pkg::q_t observation_i[OBS],noise_i[ACTIONS],
  input avg_fixed_pkg::q_t slope_i,floor_i,beta2_i,actor_lr_i,critic_lr_i,epsilon_i,
  output logic busy_o,done_o,
  output avg_fixed_pkg::q_t action_o[ACTIONS],value_o,action_error_o[ACTIONS]
);
  import avg_fixed_pkg::*;
  typedef enum logic[4:0] {IDLE,AFWD,AWAIT,SFWD,SWAIT,CFWD,CWAIT,
    CBACK,CBWAIT,SBACK,SBWAIT,ABACK,ABWAIT,ALEARN,ALWAIT} phase_t;
  phase_t phase;
  logic actor_done,critic_done,sample_done,actor_busy,critic_busy;
  logic context_valid,errors_valid;
  q_t observation[OBS],noise[ACTIONS],actor_output[2*ACTIONS],head_errors[2*ACTIONS];
  q_t critic_inputs[OBS+ACTIONS],critic_error[OBS+ACTIONS],critic_seed[1],critic_output[1];
  assign busy_o=(phase!=IDLE);
  assign critic_seed[0]=-ONE;
  assign value_o=critic_output[0];
  for(genvar i=0;i<OBS;i=i+1)assign critic_inputs[i]=observation[i];
  for(genvar i=0;i<ACTIONS;i=i+1)begin
    assign critic_inputs[OBS+i]=action_o[i];
    assign action_error_o[i]=critic_error[OBS+i];
  end
  avg_network_heads #(.INPUTS(OBS),.HIDDEN(HIDDEN),.ACTIONS(ACTIONS),.ACTOR(1)) actor(
    .clk,.rst_n,.cfg_we(cfg_we&&!busy_o&&!cfg_role),.cfg_layer,.cfg_neuron,.cfg_index,.cfg_value,
    .forward_i(phase==AFWD),.propagate_i(phase==ABACK),.learn_i(phase==ALEARN),
    .inputs_i(observation),.output_error_i(head_errors),.slope_i,.floor_i,.beta2_i,
    .lr_i(actor_lr_i),.epsilon_i,.busy_o(actor_busy),.done_o(actor_done),
    .outputs_o(actor_output),.input_error_o());
  avg_action_path #(.ACTIONS(ACTIONS)) sample(
    .clk,.rst_n,.forward_i(phase==SFWD),.backward_i(phase==SBACK),
    .heads_i(actor_output),.noise_i(noise),.action_error_i(action_error_o),
    .entropy_alpha_i(64'sd0),.log_prob_o(),
    .done_o(sample_done),.action_o,.head_error_o(head_errors));
  avg_network_heads #(.INPUTS(OBS+ACTIONS),.HIDDEN(HIDDEN),.ACTIONS(ACTIONS),
                      .ACTOR(0),.EXPORT_INPUT_ERRORS(1)) critic(
    .clk,.rst_n,.cfg_we(cfg_we&&!busy_o&&cfg_role),.cfg_layer,.cfg_neuron,.cfg_index,.cfg_value,
    .forward_i(phase==CFWD),.propagate_i(phase==CBACK),.learn_i(1'b0),
    .inputs_i(critic_inputs),.output_error_i(critic_seed),.slope_i,.floor_i,.beta2_i,
    .lr_i(critic_lr_i),.epsilon_i,.busy_o(critic_busy),.done_o(critic_done),
    .outputs_o(critic_output),.input_error_o(critic_error));
  always_ff @(posedge clk)begin
    if(!rst_n)begin
      phase<=IDLE;context_valid<=0;errors_valid<=0;done_o<=0;
      for(integer i=0;i<OBS;i=i+1)observation[i]<=0;
      for(integer i=0;i<ACTIONS;i=i+1)noise[i]<=0;
    end else begin
      done_o<=0;
      assert(!(busy_o&&(cfg_we||forward_i||propagate_i||learn_i)))else $fatal(1,"Bridge busy");
      assert(integer'(cfg_we)+integer'(forward_i)+integer'(propagate_i)+integer'(learn_i)<=1)
        else $fatal(1,"Overlapping bridge commands");
      if(cfg_we)begin context_valid<=0;errors_valid<=0;end
      if(propagate_i)assert(context_valid&&!errors_valid)else $fatal(1,"No fresh action context");
      if(learn_i)assert(context_valid&&errors_valid)else $fatal(1,"No actor errors");
      case(phase)
        IDLE:begin
          if(forward_i)begin
            for(integer i=0;i<OBS;i=i+1)observation[i]<=observation_i[i];
            for(integer i=0;i<ACTIONS;i=i+1)noise[i]<=noise_i[i];
            context_valid<=0;errors_valid<=0;phase<=AFWD;
          end else if(propagate_i)phase<=CBACK;
          else if(learn_i)phase<=ALEARN;
        end
        AFWD:phase<=AWAIT;
        AWAIT:if(actor_done)phase<=SFWD;
        SFWD:phase<=SWAIT;
        SWAIT:if(sample_done)phase<=CFWD;
        CFWD:phase<=CWAIT;
        CWAIT:if(critic_done)begin phase<=IDLE;done_o<=1;context_valid<=1;end
        CBACK:phase<=CBWAIT;
        CBWAIT:if(critic_done)phase<=SBACK;
        SBACK:phase<=SBWAIT;
        SBWAIT:if(sample_done)phase<=ABACK;
        ABACK:phase<=ABWAIT;
        ABWAIT:if(actor_done)begin phase<=IDLE;done_o<=1;errors_valid<=1;end
        ALEARN:phase<=ALWAIT;
        ALWAIT:if(actor_done)begin phase<=IDLE;done_o<=1;context_valid<=0;errors_valid<=0;end
        default:phase<=IDLE;
      endcase
    end
  end
endmodule
''',
    'avg_feature_block.sv': r'''// One actor OR critic feature block: two affine/LeakyReLU layers + norm.
// Boundary is dL/d(normalized features), supplied by the not-yet-integrated
// heads/loss graph. It is NOT a supplied parameter gradient or weight update.
`timescale 1ns/1ps
module avg_wide_sum #(parameter integer N=4)(
  input avg_fixed_pkg::wide_t terms [N],
  output avg_fixed_pkg::wide_t result
);
  if(N==1) begin: leaf
    assign result=terms[0];
  end else begin: branch
    localparam integer LEFT=N/2, RIGHT=N-LEFT;
    avg_fixed_pkg::wide_t lower[LEFT],upper[RIGHT],lower_sum,upper_sum;
    for(genvar i=0;i<LEFT;i=i+1)assign lower[i]=terms[i];
    for(genvar i=0;i<RIGHT;i=i+1)assign upper[i]=terms[LEFT+i];
    avg_wide_sum #(.N(LEFT)) left_sum(.terms(lower),.result(lower_sum));
    avg_wide_sum #(.N(RIGHT)) right_sum(.terms(upper),.result(upper_sum));
    assign result=lower_sum+upper_sum;
  end
endmodule

module avg_feature_block #(
  parameter integer INPUTS=3, HIDDEN=4,
  // Integrated heads supply a stable boundary after their backward phase.
  // Default retains the original forward-latched standalone interface.
  parameter bit DYNAMIC_BOUNDARY=0, EXPORT_INPUT_ERRORS=0
)(
  input logic clk,rst_n,
  input logic cfg_we,
  input integer cfg_layer,cfg_neuron,cfg_index,
  input avg_fixed_pkg::q_t cfg_value,
  input logic forward_i,tick_i,learn_i,
  input avg_fixed_pkg::q_t inputs_i [INPUTS], boundary_i [HIDDEN],
  input avg_fixed_pkg::q_t slope_i,floor_i,beta2_i,lr_i,epsilon_i,
  output logic busy_o,done_o,
  output avg_fixed_pkg::q_t normalized_o [HIDDEN], input_error_o [INPUTS]
);
  import avg_fixed_pkg::*;
  typedef enum logic[3:0] {IDLE,START0,WAIT0,START1,WAIT1,NORMALIZE,
                          STARTBACK,WAITBACK,COMMIT,STARTLEARN,WAITLEARN,
                          INPUTBACK,INPUTWAIT,INPUTCOMMIT} phase_t;
  phase_t phase;
  q_t z0[HIDDEN],h0[HIDDEN],eh0[HIDDEN],ez0[HIDDEN];
  q_t z1[HIDDEN],h1[HIDDEN],eh1[HIDDEN],ez1[HIDDEN];
  q_t w0[HIDDEN][INPUTS+1],m0[HIDDEN][INPUTS+1],g0[HIDDEN][INPUTS+1];
  q_t w1[HIDDEN][HIDDEN+1],m1[HIDDEN][HIDDEN+1],g1[HIDDEN][HIDDEN+1];
  wide_t v0[HIDDEN][INPUTS+1],v1[HIDDEN][HIDDEN+1];
  q_t bp0[HIDDEN],bp1[HIDDEN];
  wide_t back0[HIDDEN][INPUTS],back1[HIDDEN][HIDDEN];
  logic[HIDDEN-1:0] done0,done1,seen0,seen1;
  q_t boundary[HIDDEN],effective_boundary[HIDDEN],input_saved[INPUTS],target0[HIDDEN],target1[HIDDEN];
  q_t norm_q,denom_q,ed_q,en_q,ed_next,safe_denom;
  wide_t squares[HIDDEN],norm_sum,ed_terms[HIDDEN],ed_sum;
  wide_t incoming[HIDDEN][HIDDEN],incoming_sum[HIDDEN];
  wide_t input_terms[INPUTS][HIDDEN],input_sums[INPUTS];
  logic forward0,forward1,backward1,error_commit,learning;
  logic has_forward;
  integer ticks_q;
  assign forward0=(phase==START0);
  assign forward1=(phase==START1);
  assign backward1=(phase==STARTBACK);
  assign error_commit=(phase==COMMIT);
  assign learning=(phase==STARTLEARN);
  assign busy_o=(phase!=IDLE);
  // Combinational outputs also evaluate before the first reset clock.
  assign safe_denom=(denom_q>0)?denom_q:ONE;
  for(genvar n=0;n<HIDDEN;n=n+1) begin: neurons
    avg_neuron_tile #(.FANIN(INPUTS)) layer0(
      .clk,.rst_n,.cfg_we(cfg_we&&!busy_o&&cfg_layer==0&&cfg_neuron==n),
      .cfg_index,.cfg_value,.forward_i(forward0),.backward_i(phase==INPUTBACK),
      .error_i(error_commit),.learn_i(learning),.pre_i(input_saved),
      .error_target_i(target0[n]),.slope_i,.beta2_i,.lr_i,.epsilon_i,
      .done_o(done0[n]),.z_o(z0[n]),.h_o(h0[n]),.eh_o(eh0[n]),.ez_o(ez0[n]),
      .back_o(back0[n]),.weights_o(w0[n]),.first_o(m0[n]),.second_o(v0[n]),
      .gradients_o(g0[n]),.beta_power_o(bp0[n]));
    avg_neuron_tile #(.FANIN(HIDDEN)) layer1(
      .clk,.rst_n,.cfg_we(cfg_we&&!busy_o&&cfg_layer==1&&cfg_neuron==n),
      .cfg_index,.cfg_value,.forward_i(forward1),.backward_i(backward1),
      .error_i(error_commit),.learn_i(learning),.pre_i(h0),
      .error_target_i(target1[n]),.slope_i,.beta2_i,.lr_i,.epsilon_i,
      .done_o(done1[n]),.z_o(z1[n]),.h_o(h1[n]),.eh_o(eh1[n]),.ez_o(ez1[n]),
      .back_o(back1[n]),.weights_o(w1[n]),.first_o(m1[n]),.second_o(v1[n]),
      .gradients_o(g1[n]),.beta_power_o(bp1[n]));
    assign squares[n]=wide_t'(h1[n])*wide_t'(h1[n]);
    assign effective_boundary[n]=DYNAMIC_BOUNDARY?boundary_i[n]:boundary[n];
    assign normalized_o[n]=(phase==STARTLEARN || phase==WAITLEARN)?64'sd0:divq(h1[n],safe_denom);
    assign ed_terms[n]=(phase==COMMIT)?-wide_t'(divq(mulq(effective_boundary[n],divq(h1[n],safe_denom)),safe_denom)):128'sd0;
    assign target1[n]=(phase==COMMIT)?addq(divq(effective_boundary[n],safe_denom),
                              mulq(en_q,(norm_q==0)?64'sd0:divq(h1[n],norm_q))):64'sd0;
    for(genvar j=0;j<HIDDEN;j=j+1) begin: incoming_edges
      assign incoming[n][j]=back1[j][n];
    end
    avg_wide_sum #(.N(HIDDEN)) errors(.terms(incoming[n]),.result(incoming_sum[n]));
    assign target0[n]=rounded(incoming_sum[n]);
  end
  avg_wide_sum #(.N(HIDDEN)) norms(.terms(squares),.result(norm_sum));
  for(genvar i=0;i<INPUTS;i=i+1)begin: input_error_reduction
    for(genvar n=0;n<HIDDEN;n=n+1)assign input_terms[i][n]=back0[n][i];
    avg_wide_sum #(.N(HIDDEN)) sum(.terms(input_terms[i]),.result(input_sums[i]));
  end
  avg_wide_sum #(.N(HIDDEN)) denominator_errors(.terms(ed_terms),.result(ed_sum));
  assign ed_next=sat(ed_sum);
  always_ff @(posedge clk) begin
    if(!rst_n) begin
      phase<=IDLE; done_o<=0; seen0<=0; seen1<=0;
      has_forward<=0;ticks_q<=0;
      norm_q<=0;denom_q<=ONE;ed_q<=0;en_q<=0;
      for(integer i=0;i<INPUTS;i=i+1)input_saved[i]<=0;
      for(integer i=0;i<INPUTS;i=i+1)input_error_o[i]<=0;
      for(integer i=0;i<HIDDEN;i=i+1)boundary[i]<=0;
    end else begin
      done_o<=0;
      assert (!(busy_o && (forward_i || tick_i || learn_i || cfg_we)))
        else $fatal(1,"Command while feature block busy");
      assert ((integer'(forward_i)+integer'(tick_i)+integer'(learn_i)+integer'(cfg_we))<=1)
        else $fatal(1,"Overlapping commands");
      assert (floor_i>0 && epsilon_i>0 && beta2_i>0 && beta2_i<ONE)
        else $fatal(1,"Unsupported numerical configuration");
      if(tick_i || learn_i) assert(has_forward)
        else $fatal(1,"Error/learning command without a forward pass");
      if(learn_i) assert(ticks_q>=8)
        else $fatal(1,"Learning before PC errors have settled");
      if(cfg_we) begin
        assert(cfg_layer>=0 && cfg_layer<=1 && cfg_neuron>=0 && cfg_neuron<HIDDEN &&
               cfg_index>=0 && cfg_index<=((cfg_layer==0)?INPUTS:HIDDEN))
          else $fatal(1,"Invalid local parameter address");
        has_forward<=0;
      end
      case(phase)
        IDLE: begin
          if(forward_i) begin
            for(integer i=0;i<INPUTS;i=i+1)input_saved[i]<=inputs_i[i];
            for(integer i=0;i<INPUTS;i=i+1)input_error_o[i]<=0;
            for(integer i=0;i<HIDDEN;i=i+1)boundary[i]<=boundary_i[i];
            ed_q<=0;en_q<=0;phase<=START0;has_forward<=1;ticks_q<=0;
          end else if(tick_i) phase<=STARTBACK;
          else if(learn_i) phase<=STARTLEARN;
        end
        START0:phase<=WAIT0;
        WAIT0:if(&done0)phase<=START1;
        START1:phase<=WAIT1;
        WAIT1:if(&done1)phase<=NORMALIZE;
        NORMALIZE:begin
          norm_q<=rootq(128'(norm_sum));
          denom_q<=(rootq(128'(norm_sum))<floor_i)?floor_i:rootq(128'(norm_sum));
          phase<=IDLE;done_o<=1;
        end
        STARTBACK:phase<=WAITBACK;
        WAITBACK:if(&done1)phase<=COMMIT;
        COMMIT:begin
          ticks_q<=ticks_q+1;
          ed_q<=ed_next;en_q<=(norm_q>=floor_i)?ed_q:64'sd0;
          if(EXPORT_INPUT_ERRORS && ticks_q>=7)phase<=INPUTBACK;
          else begin phase<=IDLE;done_o<=1;end
        end
        INPUTBACK:phase<=INPUTWAIT;
        INPUTWAIT:if(&done0)phase<=INPUTCOMMIT;
        INPUTCOMMIT:begin
          for(integer i=0;i<INPUTS;i=i+1)input_error_o[i]<=rounded(input_sums[i]);
          phase<=IDLE;done_o<=1;
        end
        STARTLEARN:begin seen0<=0;seen1<=0;phase<=WAITLEARN;end
        WAITLEARN:begin
          seen0<=seen0|done0;seen1<=seen1|done1;
          if((&(seen0|done0))&&(&(seen1|done1)))begin
            phase<=IDLE;done_o<=1;has_forward<=0;
          end
        end
        default:phase<=IDLE;
      endcase
    end
  end
endmodule
''',
    'avg_fixed_pkg.sv': r'''// Integer executable contract. Wide division/sqrt are functional arithmetic;
// they still require a scheduled physical implementation before area claims.
`timescale 1ns/1ps
`ifndef AVG_FRAC
`define AVG_FRAC 48
`endif
package avg_fixed_pkg;
  localparam integer F = `AVG_FRAC;
  typedef logic signed [63:0] q_t;
  typedef logic signed [127:0] wide_t;
  localparam q_t ONE = 64'sd1 <<< F;
  function automatic q_t sat(input wide_t a);
    if (a > 128'sh7fffffffffffffff) return 64'sh7fffffffffffffff;
    if (a < -128'sh8000000000000000) return 64'sh8000000000000000;
    return a[63:0];
  endfunction
  function automatic q_t rounded(input wide_t a);
    wide_t mag;
    mag = (a < 0) ? -a : a;
    mag = (mag + (128'sd1 <<< (F-1))) >>> F;
    return sat((a < 0) ? -mag : mag);
  endfunction
  function automatic q_t addq(input q_t a, b);
    return sat(wide_t'(a) + wide_t'(b));
  endfunction
  function automatic q_t mulq(input q_t a, b);
    return rounded(wide_t'(a) * wide_t'(b));
  endfunction
  function automatic q_t divq(input q_t a, b);
    // Truncate toward zero; zero divisors are a protocol violation.
    if (b == 0) begin
`ifndef SYNTHESIS
      $error("AVG zero divisor");
`endif
      return 0;
    end
    return sat((wide_t'(a) <<< F) / wide_t'(b));
  endfunction
  function automatic q_t rootq(input logic [127:0] a);
    logic [127:0] remnant, result, bitval;
    remnant=a; result=0; bitval=128'd1 << 126;
    for (integer k=0;k<64;k=k+1) begin
      if (remnant >= result + bitval) begin
        remnant=remnant-result-bitval; result=(result>>1)+bitval;
      end else result=result>>1;
      bitval=bitval>>2;
    end
    return sat(wide_t'(result));
  endfunction
endpackage
''',
    'avg_network_heads.sv': r'''// Actor (mean + clamped log-variance) or critic (scalar value).
// Explicit phased FPA schedule: head errors settle, head contributions reduce,
// then eight synchronous feature PC ticks. Same frozen forward context/weights
// throughout propagation; no claim of global-graph tick-for-tick equivalence.
`timescale 1ns/1ps
module avg_network_heads #(
  parameter integer INPUTS=3,HIDDEN=3,ACTIONS=2,
  parameter bit ACTOR=1,
  parameter bit EXPORT_INPUT_ERRORS=0,
  parameter integer OUTPUTS=ACTOR?2*ACTIONS:1
)(
  input logic clk,rst_n,cfg_we,
  input integer cfg_layer,cfg_neuron,cfg_index,
  input avg_fixed_pkg::q_t cfg_value,
  input logic forward_i,propagate_i,learn_i,
  input avg_fixed_pkg::q_t inputs_i[INPUTS],output_error_i[OUTPUTS],
  input avg_fixed_pkg::q_t slope_i,floor_i,beta2_i,lr_i,epsilon_i,
  output logic busy_o,done_o,
  output avg_fixed_pkg::q_t outputs_o[OUTPUTS],input_error_o[INPUTS]
);
  import avg_fixed_pkg::*;
  typedef enum logic[3:0] {IDLE,FSTART,FWAIT,HSTART,HWAIT,ERROR1,ERROR2,
                          BSTART,BWAIT,FERROR,FERRORWAIT,LSTART,LWAIT} phase_t;
  phase_t phase;
  logic context_valid,errors_valid,feature_done,feature_busy,seen_feature;
  logic [OUTPUTS-1:0] head_done,seen_heads;
  integer ticks;
  q_t normalized[HIDDEN],feature_boundary[HIDDEN],seed[OUTPUTS],raw[OUTPUTS],saved_inputs[INPUTS];
  q_t head_h[OUTPUTS],head_eh[OUTPUTS],head_ez[OUTPUTS],gated_error[OUTPUTS];
  q_t hw[OUTPUTS][HIDDEN+1],hm[OUTPUTS][HIDDEN+1],hg[OUTPUTS][HIDDEN+1],hbp[OUTPUTS];
  wide_t hv[OUTPUTS][HIDDEN+1],back[OUTPUTS][HIDDEN],terms[HIDDEN][OUTPUTS],sums[HIDDEN];
  assign busy_o=(phase!=IDLE);
  avg_feature_block #(.INPUTS(INPUTS),.HIDDEN(HIDDEN),.DYNAMIC_BOUNDARY(1),
                      .EXPORT_INPUT_ERRORS(EXPORT_INPUT_ERRORS)) features(
    .clk,.rst_n,.cfg_we(cfg_we&&!busy_o&&cfg_layer<2),.cfg_layer,.cfg_neuron,.cfg_index,.cfg_value,
    .forward_i(phase==FSTART),.tick_i(phase==FERROR),.learn_i(phase==LSTART),
    .inputs_i(saved_inputs),.boundary_i(feature_boundary),.slope_i,.floor_i,.beta2_i,.lr_i,.epsilon_i,
    .busy_o(feature_busy),.done_o(feature_done),.normalized_o(normalized),.input_error_o);
  for(genvar o=0;o<OUTPUTS;o=o+1)begin: heads
    if(ACTOR && o>=ACTIONS)begin: variance_head
      assign outputs_o[o]=(raw[o]<-20*ONE)?-20*ONE:((raw[o]>2*ONE)?2*ONE:raw[o]);
      // Match clamp's derivative at BOTH equality boundaries.
      assign gated_error[o]=(raw[o]>=-20*ONE && raw[o]<=2*ONE)?seed[o]:64'sd0;
    end else begin: linear_head
      assign outputs_o[o]=raw[o];
      assign gated_error[o]=seed[o];
    end
    avg_neuron_tile #(.FANIN(HIDDEN),.LINEAR(1)) neuron(
      .clk,.rst_n,.cfg_we(cfg_we&&!busy_o&&cfg_layer==2&&cfg_neuron==o),.cfg_index,.cfg_value,
      .forward_i(phase==HSTART),.backward_i(phase==BSTART),
      .error_i(phase==ERROR1 || phase==ERROR2),.learn_i(phase==LSTART),
      .pre_i(normalized),.error_target_i(gated_error[o]),.slope_i,.beta2_i,.lr_i,.epsilon_i,
      .done_o(head_done[o]),.z_o(raw[o]),.h_o(head_h[o]),.eh_o(head_eh[o]),.ez_o(head_ez[o]),
      .back_o(back[o]),.weights_o(hw[o]),.first_o(hm[o]),.second_o(hv[o]),
      .gradients_o(hg[o]),.beta_power_o(hbp[o]));
  end
  for(genvar i=0;i<HIDDEN;i=i+1)begin: boundary_reduction
    for(genvar o=0;o<OUTPUTS;o=o+1)assign terms[i][o]=back[o][i];
    avg_wide_sum #(.N(OUTPUTS)) sum(.terms(terms[i]),.result(sums[i]));
  end
  always_ff @(posedge clk)begin
    if(!rst_n)begin
      phase<=IDLE;context_valid<=0;errors_valid<=0;done_o<=0;ticks<=0;
      seen_feature<=0;seen_heads<=0;
      for(integer i=0;i<HIDDEN;i=i+1)feature_boundary[i]<=0;
      for(integer i=0;i<INPUTS;i=i+1)saved_inputs[i]<=0;
      for(integer o=0;o<OUTPUTS;o=o+1)seed[o]<=0;
    end else begin
      done_o<=0;
      assert(!(busy_o&&(cfg_we||forward_i||propagate_i||learn_i)))
        else $fatal(1,"Network command while busy");
      assert(integer'(cfg_we)+integer'(forward_i)+integer'(propagate_i)+integer'(learn_i)<=1)
        else $fatal(1,"Overlapping network commands");
      if(cfg_we)begin
        assert(cfg_layer>=0 && cfg_layer<=2 && cfg_neuron>=0 &&
          cfg_neuron<((cfg_layer==2)?OUTPUTS:HIDDEN) && cfg_index>=0 &&
          cfg_index<=((cfg_layer==0)?INPUTS:HIDDEN))else $fatal(1,"Invalid network address");
        context_valid<=0;errors_valid<=0;
      end
      if(propagate_i)assert(context_valid&&!errors_valid)
        else $fatal(1,"Propagation requires a fresh forward context");
      if(learn_i)assert(context_valid&&errors_valid)
        else $fatal(1,"Learning requires settled errors");
      case(phase)
        IDLE:begin
          if(forward_i)begin
            for(integer i=0;i<INPUTS;i=i+1)saved_inputs[i]<=inputs_i[i];
            context_valid<=0;errors_valid<=0;phase<=FSTART;
          end
          else if(propagate_i)begin
            for(integer o=0;o<OUTPUTS;o=o+1)seed[o]<=output_error_i[o];
            phase<=ERROR1;
          end else if(learn_i)phase<=LSTART;
        end
        FSTART:phase<=FWAIT;
        FWAIT:if(feature_done)phase<=HSTART;
        HSTART:phase<=HWAIT;
        HWAIT:if(&head_done)begin context_valid<=1;phase<=IDLE;done_o<=1;end
        ERROR1:phase<=ERROR2;
        ERROR2:phase<=BSTART;
        BSTART:phase<=BWAIT;
        BWAIT:if(&head_done)begin
          for(integer i=0;i<HIDDEN;i=i+1)feature_boundary[i]<=rounded(sums[i]);
          ticks<=0;phase<=FERROR;
        end
        FERROR:phase<=FERRORWAIT;
        FERRORWAIT:if(feature_done)begin
          ticks<=ticks+1;
          if(ticks==7)begin errors_valid<=1;phase<=IDLE;done_o<=1;end
          else phase<=FERROR;
        end
        LSTART:begin seen_heads<=0;seen_feature<=0;phase<=LWAIT;end
        LWAIT:begin
          seen_heads<=seen_heads|head_done;seen_feature<=seen_feature|feature_done;
          if((&(seen_heads|head_done))&&(seen_feature|feature_done))begin
            context_valid<=0;errors_valid<=0;phase<=IDLE;done_o<=1;
          end
        end
        default:phase<=IDLE;
      endcase
    end
  end
endmodule
''',
    'avg_neuron_tile.sv': r'''// One permanent logical neuron. All incoming weights/moments are private.
// A single selected edge-product datapath serves forward/backward/gradient
// phases. One private iterative engine serializes Adam multiply/divide/sqrt.
`timescale 1ns/1ps
(* keep_hierarchy = "yes" *)
module avg_neuron_tile #(
  parameter integer FANIN=3,
  parameter bit LINEAR=0
)(
  input logic clk, rst_n,
  input logic cfg_we,
  input integer cfg_index,
  input avg_fixed_pkg::q_t cfg_value,
  input logic forward_i, backward_i, error_i, learn_i,
  input avg_fixed_pkg::q_t pre_i [FANIN],
  input avg_fixed_pkg::q_t error_target_i, slope_i, beta2_i, lr_i, epsilon_i,
  output logic done_o,
  output avg_fixed_pkg::q_t z_o, h_o, eh_o, ez_o,
  output avg_fixed_pkg::wide_t back_o [FANIN],
  output avg_fixed_pkg::q_t weights_o [FANIN+1],
  output avg_fixed_pkg::q_t first_o [FANIN+1],
  output avg_fixed_pkg::wide_t second_o [FANIN+1],
  output avg_fixed_pkg::q_t gradients_o [FANIN+1],
  output avg_fixed_pkg::q_t beta_power_o
);
  import avg_fixed_pkg::*;
  typedef enum logic[4:0] {IDLE,FWD,BACK,GRAD,BETA,M0_START,M0_WAIT,
    M1_START,M1_WAIT,C_START,C_WAIT,R_START,R_WAIT,D_START,D_WAIT,COMMIT} phase_t;
  phase_t phase;
  integer slot;
  wide_t accumulator, product, total;
  q_t multiplicand_a, multiplicand_b;
  q_t saved_pre [FANIN];
  wide_t vn;
  logic [255:0] moment_mix, math_a, math_b, math_result, next_mix;
  logic math_start,math_done,math_busy,math_fault;
  logic [1:0] math_op;
  typedef logic signed[255:0] math_signed_t;
  q_t denominator,ratio;
  avg_serial_math arithmetic(.clk,.rst_n,.start_i(math_start),.op_i(math_op),
    .a_i(math_a),.b_i(math_b),.busy_o(math_busy),.done_o(math_done),
    .fault_o(math_fault),.result_o(math_result));
  always_comb begin
    multiplicand_a=0; multiplicand_b=0;
    case (phase)
      FWD: begin multiplicand_a=weights_o[slot]; multiplicand_b=saved_pre[slot]; end
      BACK: begin multiplicand_a=weights_o[slot]; multiplicand_b=ez_o; end
      GRAD: begin
        multiplicand_a=ez_o;
        multiplicand_b=(slot==FANIN) ? ONE : saved_pre[slot];
      end
      BETA:begin multiplicand_a=beta_power_o;multiplicand_b=beta2_i;end
      M1_START:begin multiplicand_a=gradients_o[slot];multiplicand_b=gradients_o[slot];end
      COMMIT:begin multiplicand_a=lr_i;multiplicand_b=ratio;end
      default: begin end
    endcase
    product=wide_t'(multiplicand_a)*wide_t'(multiplicand_b);
    total=accumulator+product;
    // Second moment keeps 2*F fractional bits. Squaring then narrowing to
    // the weight format would erase small gradients before averaging.
    next_mix=moment_mix+math_result+(256'd1<<(F-1));
    math_start=0;math_op=0;math_a=0;math_b=0;
    case(phase)
      M0_START:begin math_start=1;math_a=256'($signed(second_o[slot]));math_b=256'(beta2_i);end
      M1_START:begin math_start=1;math_a=256'(product);math_b=256'(ONE-beta2_i);end
      C_START:begin math_start=1;math_op=1;math_a=256'(vn)<<F;math_b=256'(ONE-beta_power_o);end
      R_START:begin math_start=1;math_op=2;math_a={128'd0,math_result[127:0]};end
      D_START:begin
        math_start=1;math_op=1;
        math_a=256'(($signed(gradients_o[slot])<0)?-math_signed_t'($signed(gradients_o[slot])):math_signed_t'($signed(gradients_o[slot])))<<F;
        math_b=256'((denominator<0)?-math_signed_t'(denominator):math_signed_t'(denominator));
      end
      default:begin end
    endcase
  end
  always_ff @(posedge clk) begin
    if (!rst_n) begin
      phase<=IDLE; slot<=0; accumulator<=0; done_o<=0;
      z_o<=0; h_o<=0; eh_o<=0; ez_o<=0; beta_power_o<=ONE;
      vn<=0;moment_mix<=0;denominator<=ONE;ratio<=0;
      for (integer i=0;i<=FANIN;i=i+1) begin
        weights_o[i]<=0; first_o[i]<=0; second_o[i]<=0; gradients_o[i]<=0;
      end
      for (integer i=0;i<FANIN;i=i+1) begin saved_pre[i]<=0; back_o[i]<=0; end
    end else begin
      done_o<=0;
      case (phase)
        IDLE: begin
          if (cfg_we) weights_o[cfg_index]<=cfg_value;
          if (forward_i) begin
            for (integer i=0;i<FANIN;i=i+1) saved_pre[i]<=pre_i[i];
            accumulator<=wide_t'($signed(weights_o[FANIN]))<<<F;
            slot<=0; phase<=FWD; eh_o<=0; ez_o<=0;
          end else if (backward_i) begin slot<=0; phase<=BACK; end
          else if (error_i) begin
            // Nonblocking assignment preserves the OLD error bank.
            eh_o<=error_target_i;
            ez_o<=mulq(eh_o,LINEAR?ONE:((z_o>0)?ONE:slope_i));
            done_o<=1;
          end else if (learn_i) begin
            slot<=0; phase<=BETA;
          end
        end
        FWD: begin
          if (slot==FANIN-1) begin
            z_o<=rounded(total);
            h_o<=LINEAR?rounded(total):((rounded(total)>0)?rounded(total):mulq(rounded(total),slope_i));
            phase<=IDLE; done_o<=1;
          end else begin accumulator<=total; slot<=slot+1; end
        end
        BACK: begin
          back_o[slot]<=product;
          if (slot==FANIN-1) begin phase<=IDLE; done_o<=1; end
          else slot<=slot+1;
        end
        GRAD: begin
          gradients_o[slot]<=rounded(product);
          if (slot==FANIN) begin slot<=0; phase<=M0_START; end
          else slot<=slot+1;
        end
        BETA:begin beta_power_o<=rounded(product);phase<=GRAD;end
        M0_START:phase<=M0_WAIT;
        M0_WAIT:if(math_done)begin moment_mix<=math_result;phase<=M1_START;end
        M1_START:phase<=M1_WAIT;
        M1_WAIT:if(math_done)begin vn<=128'(next_mix>>F);phase<=C_START;end
        C_START:phase<=C_WAIT;
        C_WAIT:if(math_done)phase<=R_START;
        R_START:phase<=R_WAIT;
        R_WAIT:if(math_done)begin denominator<=addq(sat(wide_t'(math_result[127:0])),epsilon_i);phase<=D_START;end
        D_START:phase<=D_WAIT;
        D_WAIT:if(math_done)begin
          ratio<=sat((($signed(gradients_o[slot])<0)!=(denominator<0))?-wide_t'(math_result[127:0]):wide_t'(math_result[127:0]));
          phase<=COMMIT;
        end
        COMMIT: begin
          first_o[slot]<=gradients_o[slot]; // AVG beta1=0 only.
          second_o[slot]<=vn;
          weights_o[slot]<=addq(weights_o[slot],-rounded(product));
          if (slot==FANIN) begin phase<=IDLE; done_o<=1; end
          else begin slot<=slot+1;phase<=M0_START;end
        end
        default: phase<=IDLE;
      endcase
    end
  end
endmodule

// Unsigned modulo-2^256 multiply, exact unsigned division, and floor sqrt of
// a 128-bit radicand. All operands are captured; result holds until completion.
// No combinational multiply, divide, or unrolled root exists in this engine.
module avg_serial_math(
  input logic clk,rst_n,start_i,
  input logic[1:0] op_i,
  input logic[255:0] a_i,b_i,
  output logic busy_o,done_o,fault_o,
  output logic[255:0] result_o
);
  logic[1:0] operation;
  logic[255:0] left,right,work;
  logic[256:0] remainder,shifted_remainder;
  logic[255:0] trial,product_next,quotient_next;
  logic[8:0] remaining;
  always_comb begin
    shifted_remainder={remainder[255:0],left[255]};
    quotient_next={work[254:0],1'b0};
    if(shifted_remainder>={1'b0,right})quotient_next[0]=1;
    trial=work+right;
    product_next=work+(right[0]?left:256'd0);
  end
  always_ff @(posedge clk)begin
    if(!rst_n)begin
      busy_o<=0;done_o<=0;fault_o<=0;result_o<=0;operation<=0;
      left<=0;right<=0;work<=0;remainder<=0;remaining<=0;
    end else begin
      done_o<=0;
      if(start_i&&!busy_o)begin
        operation<=op_i;busy_o<=1;fault_o<=0;work<=0;remainder<=0;
        left<=a_i;right<=b_i;remaining<=256;
        if(op_i==2)begin remainder<={129'd0,a_i[127:0]};right<=256'd1<<126;remaining<=64;end
        if(op_i==3 || (op_i==1 && b_i==0))begin
          busy_o<=0;done_o<=1;fault_o<=1;result_o<=0;
        end
      end else if(busy_o)begin
        remaining<=remaining-1;
        case(operation)
          0:begin
            work<=product_next;left<=left<<1;right<=right>>1;
            if(remaining==1 || (right>>1)==0)begin result_o<=product_next;busy_o<=0;done_o<=1;end
          end
          1:begin
            left<=left<<1;work<=quotient_next;
            remainder<=shifted_remainder>={1'b0,right}?shifted_remainder-{1'b0,right}:shifted_remainder;
            if(remaining==1)begin result_o<=quotient_next;busy_o<=0;done_o<=1;end
          end
          2:begin
            if(remainder>={1'b0,trial})begin remainder<=remainder-{1'b0,trial};work<=(work>>1)+right;end
            else work<=work>>1;
            right<=right>>2;
            if(remaining==1)begin
              result_o<=(remainder>={1'b0,trial})?(work>>1)+right:work>>1;
              busy_o<=0;done_o<=1;
            end
          end
          default:begin busy_o<=0;done_o<=1;fault_o<=1;end
        endcase
      end
    end
  end
endmodule
''',
    'avg_td_scaler.sv': r'''// Welford return-based AVG TD scaler. Each scalar statistic owns mean/M2/count.
// Statistics use signed 128-bit Q*.F; data paths remain signed 64-bit Q*.F.
`timescale 1ns/1ps
package avg_stats_math;
  import avg_fixed_pkg::*;
  typedef logic signed[255:0] huge_t;
  function automatic wide_t wmul(input wide_t a,b);
    huge_t p,mag,result;
    p=huge_t'(a)*huge_t'(b);mag=(p<0)?-p:p;
    result=(mag+(256'sd1<<<(F-1)))>>>F;
    if(p<0)result=-result;
    return wide_t'(result);
  endfunction
  function automatic wide_t sample32(input wide_t a);
    logic[127:0] mag,base,remnant,half;
    integer highest,shift;
    mag=128'((a<0)?-a:a);highest=0;
    for(integer i=0;i<128;i=i+1)if(mag[i])highest=i;
    shift=highest-23;
    if(shift<=0)return a;
    base=mag>>shift;remnant=mag-(base<<shift);half=128'd1<<(shift-1);
    if(remnant>half || (remnant==half && base[0]))base=base+1;
    mag=base<<shift;
    return (a<0)?-wide_t'(mag):wide_t'(mag);
  endfunction
endpackage

module avg_td_scaler(
  input logic clk,rst_n,update_i,terminated_i,
  input avg_fixed_pkg::q_t reward_i,log_prob_i,alpha_i,gamma_i,
  output logic done_o,
  output avg_fixed_pkg::q_t sigma_o
);
  import avg_fixed_pkg::*;
  import avg_stats_math::*;
  logic[31:0] count[3],count_next[3];
  wide_t mean[3],m2[3],mean_next[3],m2_next[3],sample[3],delta[3];
  wide_t episode_return,episode_next,variance;
  q_t entropy_reward,sigma_next;
  always_comb begin
    entropy_reward=0;episode_next=episode_return;variance=0;sigma_next=sigma_o;
    for(integer i=0;i<3;i=i+1)begin
      count_next[i]=count[i];mean_next[i]=mean[i];m2_next[i]=m2[i];sample[i]=0;delta[i]=0;
    end
    if(update_i)begin
    entropy_reward=addq(reward_i,-mulq(alpha_i,log_prob_i));
    episode_next=episode_return+wide_t'(entropy_reward);
    sample[0]=sample32(wide_t'(entropy_reward));
    sample[1]=sample32(terminated_i?128'sd0:wide_t'(gamma_i));
    sample[2]=sample32(wmul(episode_next,episode_next));
    for(integer i=0;i<3;i=i+1)begin
      count_next[i]=count[i];mean_next[i]=mean[i];m2_next[i]=m2[i];delta[i]=0;
      if(i<2 || terminated_i)begin
        count_next[i]=count[i]+1;
        delta[i]=sample[i]-mean[i];
        mean_next[i]=mean[i]+delta[i]/wide_t'({96'd0,count_next[i]});
        m2_next[i]=m2[i]+wmul(delta[i],sample[i]-mean_next[i]);
      end
    end
    variance=m2_next[0]/wide_t'({96'd0,count_next[0]})
             +wmul(m2_next[1]/wide_t'({96'd0,count_next[1]}),mean_next[2]);
    if(variance<(wide_t'(ONE)+128'sd5000)/128'sd10000)variance=(wide_t'(ONE)+128'sd5000)/128'sd10000;
    if(variance<=(wide_t'(ONE)+128'sd50)/128'sd100 && count_next[2]==0)sigma_next=ONE;
    else sigma_next=rootq(128'(variance)<<F);
    end
  end
  always_ff @(posedge clk)begin
    if(!rst_n)begin
      done_o<=0;sigma_o<=ONE;episode_return<=0;
      for(integer i=0;i<3;i=i+1)begin count[i]<=0;mean[i]<=0;m2[i]<=0;end
    end else begin
      done_o<=0;
      if(update_i)begin
        assert(count[0]!=32'hffffffff)else $fatal(1,"Scaler counter overflow");
        for(integer i=0;i<3;i=i+1)begin
          count[i]<=count_next[i];mean[i]<=mean_next[i];m2[i]<=m2_next[i];
        end
        episode_return<=terminated_i?128'sd0:episode_next;
        sigma_o<=sigma_next;done_o<=1;
      end
    end
  end
endmodule
''',
    'avg_transition.sv': r'''// Full AVG mathematical transition: actor entropy/-Q update, then TD critic
// update. Recompute saved contexts with unchanged weights between graph uses.
// Supplied observations/noise/reward/termination only; no supplied gradients.
`timescale 1ns/1ps
module avg_transition #(parameter integer OBS=17,ACTIONS=6,HIDDEN=3)(
  input logic clk,rst_n,cfg_we,cfg_role,
  input integer cfg_layer,cfg_neuron,cfg_index,
  input avg_fixed_pkg::q_t cfg_value,
  input logic act_i,update_i,terminated_i,
  input avg_fixed_pkg::q_t observation_i[OBS],noise_i[ACTIONS],next_observation_i[OBS],next_noise_i[ACTIONS],reward_i,
  input avg_fixed_pkg::q_t alpha_i,gamma_i,slope_i,floor_i,beta2_i,actor_lr_i,critic_lr_i,epsilon_i,
  output logic busy_o,done_o,
  output avg_fixed_pkg::q_t action_o[ACTIONS],log_prob_o,td_error_o,sigma_o,policy_loss_o,
  output avg_fixed_pkg::wide_t critic_loss_o
);
  import avg_fixed_pkg::*;
  typedef enum logic[5:0] {IDLE,AFWD,AWAIT,SFWD,SWAIT,SCALE,SCALEWAIT,
    NAFWD,NAWAIT,NSFWD,NSWAIT,NCFWD,NCWAIT,RAFWD,RAWAIT,RSFWD,RSWAIT,
    CCFWD,CCWAIT,CPROP,CPWAIT,SPROP,SPWAIT,APROP,APWAIT,ALEARN,ALWAIT,
    RCFWD,RCWAIT,CTPROP,CTWAIT,CLEARN,CLWAIT} phase_t;
  phase_t phase;
  logic context_valid,term,adone,cdone,sdone,scaledone,ab,cb;
  q_t observation[OBS],next_observation[OBS],noise[ACTIONS],next_noise[ACTIONS],reward;
  q_t ain[OBS],cin[OBS+ACTIONS],sample_noise[ACTIONS],aout[2*ACTIONS],cout[1],sample_action[ACTIONS],sample_lp;
  q_t head_errors[2*ACTIONS],cseed[1],cinput_errors[OBS+ACTIONS],action_error[ACTIONS];
  q_t target,current_q,next_q,next_lp,critic_td_seed;
  logic next_actor,next_critic;
  assign busy_o=(phase!=IDLE);
  assign next_actor=(phase==NAFWD || phase==NAWAIT || phase==NSFWD || phase==NSWAIT || phase==NCFWD || phase==NCWAIT);
  assign next_critic=(phase==NCFWD || phase==NCWAIT);
  for(genvar i=0;i<OBS;i=i+1)begin
    assign ain[i]=next_actor?next_observation[i]:observation[i];
    assign cin[i]=next_critic?next_observation[i]:observation[i];
  end
  for(genvar i=0;i<ACTIONS;i=i+1)begin
    assign sample_noise[i]=next_actor?next_noise[i]:noise[i];
    assign cin[OBS+i]=next_critic?sample_action[i]:action_o[i];
    assign action_error[i]=cinput_errors[OBS+i];
  end
  assign cseed[0]=(phase==CTPROP || phase==CTWAIT)?critic_td_seed:-ONE;
  avg_network_heads #(.INPUTS(OBS),.HIDDEN(HIDDEN),.ACTIONS(ACTIONS),.ACTOR(1)) actor(
    .clk,.rst_n,.cfg_we(cfg_we&&!busy_o&&!cfg_role),.cfg_layer,.cfg_neuron,.cfg_index,.cfg_value,
    .forward_i(phase==AFWD || phase==NAFWD || phase==RAFWD),.propagate_i(phase==APROP),.learn_i(phase==ALEARN),
    .inputs_i(ain),.output_error_i(head_errors),.slope_i,.floor_i,.beta2_i,.lr_i(actor_lr_i),.epsilon_i,
    .busy_o(ab),.done_o(adone),.outputs_o(aout),.input_error_o());
  avg_action_path #(.ACTIONS(ACTIONS)) sample(
    .clk,.rst_n,.forward_i(phase==SFWD || phase==NSFWD || phase==RSFWD),.backward_i(phase==SPROP),
    .heads_i(aout),.noise_i(sample_noise),.action_error_i(action_error),.entropy_alpha_i(alpha_i),
    .done_o(sdone),.action_o(sample_action),.head_error_o(head_errors),.log_prob_o(sample_lp));
  avg_network_heads #(.INPUTS(OBS+ACTIONS),.HIDDEN(HIDDEN),.ACTIONS(ACTIONS),.ACTOR(0),.EXPORT_INPUT_ERRORS(1)) critic(
    .clk,.rst_n,.cfg_we(cfg_we&&!busy_o&&cfg_role),.cfg_layer,.cfg_neuron,.cfg_index,.cfg_value,
    .forward_i(phase==NCFWD || phase==CCFWD || phase==RCFWD),
    .propagate_i(phase==CPROP || phase==CTPROP),.learn_i(phase==CLEARN),
    .inputs_i(cin),.output_error_i(cseed),.slope_i,.floor_i,.beta2_i,.lr_i(critic_lr_i),.epsilon_i,
    .busy_o(cb),.done_o(cdone),.outputs_o(cout),.input_error_o(cinput_errors));
  avg_td_scaler scaler(.clk,.rst_n,.update_i(phase==SCALE),.terminated_i(term),
    .reward_i(reward),.log_prob_i(log_prob_o),.alpha_i,.gamma_i,.done_o(scaledone),.sigma_o);
  always_ff @(posedge clk)begin
    if(!rst_n)begin
      phase<=IDLE;context_valid<=0;done_o<=0;term<=0;reward<=0;log_prob_o<=0;
      target<=0;current_q<=0;next_q<=0;next_lp<=0;td_error_o<=0;critic_td_seed<=0;policy_loss_o<=0;critic_loss_o<=0;
      for(integer i=0;i<OBS;i=i+1)begin observation[i]<=0;next_observation[i]<=0;end
      for(integer i=0;i<ACTIONS;i=i+1)begin noise[i]<=0;next_noise[i]<=0;action_o[i]<=0;end
    end else begin
      done_o<=0;
      assert(!(busy_o&&(cfg_we||act_i||update_i)))else $fatal(1,"Transition busy");
      assert(integer'(cfg_we)+integer'(act_i)+integer'(update_i)<=1)else $fatal(1,"Overlapping transition commands");
      if(cfg_we)context_valid<=0;
      if(act_i)assert(!context_valid)else $fatal(1,"Unconsumed transition");
      if(update_i)assert(context_valid)else $fatal(1,"Update without action");
      case(phase)
        IDLE:begin
          if(act_i)begin
            for(integer i=0;i<OBS;i=i+1)observation[i]<=observation_i[i];
            for(integer i=0;i<ACTIONS;i=i+1)noise[i]<=noise_i[i];
            phase<=AFWD;
          end else if(update_i)begin
            for(integer i=0;i<OBS;i=i+1)next_observation[i]<=next_observation_i[i];
            for(integer i=0;i<ACTIONS;i=i+1)next_noise[i]<=next_noise_i[i];
            reward<=reward_i;term<=terminated_i;phase<=SCALE;
          end
        end
        AFWD:phase<=AWAIT;
        AWAIT:if(adone)phase<=SFWD;
        SFWD:phase<=SWAIT;
        SWAIT:if(sdone)begin
          for(integer i=0;i<ACTIONS;i=i+1)action_o[i]<=sample_action[i];
          log_prob_o<=sample_lp;context_valid<=1;phase<=IDLE;done_o<=1;
        end
        SCALE:phase<=SCALEWAIT;
        SCALEWAIT:if(scaledone)phase<=NAFWD;
        NAFWD:phase<=NAWAIT;
        NAWAIT:if(adone)phase<=NSFWD;
        NSFWD:phase<=NSWAIT;
        NSWAIT:if(sdone)begin next_lp<=sample_lp;phase<=NCFWD;end
        NCFWD:phase<=NCWAIT;
        NCWAIT:if(cdone)begin
          next_q<=cout[0];target<=addq(reward,term?64'sd0:mulq(gamma_i,addq(cout[0],-mulq(alpha_i,next_lp))));
          phase<=RAFWD;
        end
        RAFWD:phase<=RAWAIT;
        RAWAIT:if(adone)phase<=RSFWD;
        RSFWD:phase<=RSWAIT;
        RSWAIT:if(sdone)begin
          for(integer i=0;i<ACTIONS;i=i+1)assert(sample_action[i]==action_o[i])else $fatal(1,"Action recomputation mismatch");
          assert(sample_lp==log_prob_o)else $fatal(1,"Log probability recomputation mismatch");
          phase<=CCFWD;
        end
        CCFWD:phase<=CCWAIT;
        CCWAIT:if(cdone)begin
          current_q<=cout[0];td_error_o<=addq(target,-cout[0]);
          policy_loss_o<=addq(mulq(alpha_i,log_prob_o),-cout[0]);
          critic_loss_o<=avg_stats_math::wmul(wide_t'(divq(addq(target,-cout[0]),sigma_o)),wide_t'(divq(addq(target,-cout[0]),sigma_o)));
          critic_td_seed<=sat(-2*wide_t'(divq(divq(addq(target,-cout[0]),sigma_o),sigma_o)));phase<=CPROP;
        end
        CPROP:phase<=CPWAIT;
        CPWAIT:if(cdone)phase<=SPROP;
        SPROP:phase<=SPWAIT;
        SPWAIT:if(sdone)phase<=APROP;
        APROP:phase<=APWAIT;
        APWAIT:if(adone)phase<=ALEARN;
        ALEARN:phase<=ALWAIT;
        ALWAIT:if(adone)phase<=RCFWD;
        RCFWD:phase<=RCWAIT;
        RCWAIT:if(cdone)begin
          assert(cout[0]==current_q)else $fatal(1,"Critic changed during actor update");
          phase<=CTPROP;
        end
        CTPROP:phase<=CTWAIT;
        CTWAIT:if(cdone)phase<=CLEARN;
        CLEARN:phase<=CLWAIT;
        CLWAIT:if(cdone)begin phase<=IDLE;done_o<=1;context_valid<=0;end
        default:phase<=IDLE;
      endcase
    end
  end
endmodule
''',
}

def emit_avg_rtl():
    """Materialize embedded AVG RTL as generated run inputs."""
    directory = ROOT / 'runs/avg_rtl_sources'
    directory.mkdir(parents=True, exist_ok=True)
    for name, source in AVG_RTL.items():
        path = directory / name
        if not path.exists() or path.read_text() != source:
            path.write_text(source)
    return directory


def avg_serial_math_verify(output, *, seed=307, random_cases=160):
    """Exercise the actual iterative RTL against Python integer arithmetic."""
    import random
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=True)
    if (output/'arithmetic_audit.json').exists():raise FileExistsError('Preserve completed arithmetic evidence')
    rng=random.Random(seed);mask=(1<<256)-1
    cases=[]
    edges=[0,1,2,3,(1<<63)-1,1<<63,(1<<64)-1,1<<127,(1<<128)-1,1<<255,mask]
    for a in edges:
        for b in edges:
            cases.extend([(0,a,b,(a*b)&mask,0),(1,a,b,a//b if b else 0,int(b==0))])
    for bit in range(128):
        for offset in (-1,0,1):
            a=max(0,min((1<<128)-1,(1<<bit)+offset));cases.append((2,a,0,math.isqrt(a),0))
    for root in (0,1,2,3,(1<<32)-1,1<<32,(1<<63)-1,1<<63,(1<<64)-1):
        for offset in (-1,0,1):
            a=max(0,min((1<<128)-1,root*root+offset));cases.append((2,a,0,math.isqrt(a),0))
    for _ in range(random_cases):
        a=rng.getrandbits(256);b=rng.getrandbits(256)
        cases.extend([(0,a,b,(a*b)&mask,0),(1,a,b,a//b if b else 0,int(b==0))])
        a=rng.getrandbits(128);cases.append((2,a,0,math.isqrt(a),0))
    literal=lambda x:f"256'h{x:064x}"
    lines=['module tb;reg clk=0;always #5 clk=~clk;',
        'reg rst_n=0,start_i=0;reg[1:0]op_i=0;reg[255:0]a_i=0,b_i=0;',
        'wire busy_o,done_o,fault_o;wire[255:0]result_o;integer cycles,checks=0;',
        'avg_serial_math dut(.*);',
        'task automatic run(input[1:0]op,input[255:0]a,b,want,input bad);begin',
        '@(negedge clk);start_i=1;op_i=op;a_i=a;b_i=b;@(negedge clk);start_i=0;',
        # Change the input bus during work to check operand capture.
        'a_i=~a;b_i=~b;op_i=3;cycles=0;',
        'while(!done_o)begin @(negedge clk);cycles=cycles+1;if(cycles>257)$fatal(1,"arithmetic timeout");end',
        'if(result_o!==want || fault_o!==bad || busy_o)$fatal(1,"arithmetic mismatch op=%d a=%h b=%h got=%h want=%h",op,a,b,result_o,want);',
        'if(op==1 && !bad && cycles!=256)$fatal(1,"divider cycle count");',
        'if(op==2 && cycles!=64)$fatal(1,"root cycle count");',
        '@(negedge clk);if(done_o || result_o!==want)$fatal(1,"result hold/done pulse");checks=checks+1;end endtask',
        'initial begin repeat(3)@(negedge clk);rst_n=1;']
    for op,a,b,want,bad in cases:lines.append(f'run(2\'d{op},{literal(a)},{literal(b)},{literal(want)},1\'b{bad});')
    # Reset during active arithmetic must cancel it without a late completion.
    lines += ['@(negedge clk);op_i=1;a_i=123;b_i=7;start_i=1;@(negedge clk);start_i=0;',
        'repeat(17)@(negedge clk);rst_n=0;@(negedge clk);rst_n=1;',
        'repeat(260)begin @(negedge clk);if(busy_o || done_o)$fatal(1,"reset cancellation");end',
        'run(1,123,7,17,0);run(3,0,0,0,1);',
        '$display("PASS serialized arithmetic %0d vectors",checks);$finish;end endmodule']
    tb=output/'arithmetic_tb.sv';tb.write_text('\n'.join(lines)+'\n')
    source=output/'avg_neuron_tile.sv';shutil.copyfile(emit_avg_rtl()/'avg_neuron_tile.sv',source)
    pkg=output/'avg_fixed_pkg.sv';shutil.copyfile(emit_avg_rtl()/'avg_fixed_pkg.sv',pkg)
    command=['iverilog','-g2012','-s','tb','-o',str(output/'arithmetic_sim'),str(pkg),str(source),str(tb)]
    start=time.monotonic();compiled=subprocess.run(command,capture_output=True,text=True,timeout=60)
    (output/'arithmetic_compile.log').write_text(compiled.stdout+compiled.stderr)
    if compiled.returncode:raise RuntimeError('Arithmetic compile failed: '+str(output/'arithmetic_compile.log'))
    simulated=subprocess.run(['vvp',str(output/'arithmetic_sim')],capture_output=True,text=True,timeout=60)
    (output/'arithmetic_simulation.log').write_text(simulated.stdout+simulated.stderr)
    report={'passed':simulated.returncode==0 and 'PASS serialized arithmetic' in simulated.stdout,
        'vectors':len(cases)+2,'seed':seed,'elapsed_seconds':time.monotonic()-start,
        'division_cycles':256,'sqrt_cycles':64,'multiply_cycles':'1 to 256, ends when multiplier shifts to zero',
        'reset_cancellation_checked':True,'command':command,
        'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [pkg,source,tb]}}
    (output/'arithmetic_audit.json').write_text(json.dumps(report,indent=2)+'\n');return report


def avg_serial_math_cli():
    parser=argparse.ArgumentParser(description='Verify iterative neuron arithmetic against Python integers')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--tile',action='store_true',help='Also verify complete native and converted eight-input neuron updates')
    args=parser.parse_args();report=avg_serial_math_verify(args.output)
    if args.tile:
        report['tile']=avg_serial_tile_verify(args.output/'tile')
        report['converted_tile']=avg_serial_tile_verify(args.output/'converted_tile',converted=True)
        report['passed']=report['passed'] and report['tile']['passed'] and report['converted_tile']['passed']
    (args.output/'serial_audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2));return 0 if report['passed'] else 1


def avg_serial_tile_verify(output, *, fanin=8, updates=12, converted=False):
    """Check one tile, including tiny gradients, sign changes, state and latency."""
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=True)
    if (output/'tile_audit.json').exists():raise FileExistsError('Preserve completed tile evidence')
    q=avg_tile_bridge_Fixed(40);rng=np.random.default_rng(307)
    w=[q.encode(float(x)) for x in rng.normal(0,.1,fanin+1)];v=[0]*(fanin+1);bp=q.one
    beta=q.encode(.999);lr=q.encode(.0003);eps=q.encode(1e-8);slope=q.encode(.01)
    lit=avg_tile_bridge_literal;checks=0
    lines=['module tb;import avg_fixed_pkg::*;logic clk=0,rst_n=0;always #5 clk=~clk;',
        'logic cfg_we=0,forward_i=0,backward_i=0,error_i=0,learn_i=0,done_o;integer cfg_index=0,cycles=0,learn_start;',
        f'q_t cfg_value=0,pre_i[{fanin}],error_target_i=0,z_o,h_o,eh_o,ez_o,beta_power_o;',
        f'q_t weights_o[{fanin+1}],first_o[{fanin+1}],gradients_o[{fanin+1}];wide_t second_o[{fanin+1}],back_o[{fanin}];',
        f'avg_neuron_tile #(.FANIN({fanin})) dut(.clk,.rst_n,.cfg_we,.cfg_index,.cfg_value,.forward_i,.backward_i,.error_i,.learn_i,.pre_i,.error_target_i,',
        f'.slope_i({lit(slope)}),.beta2_i({lit(beta)}),.lr_i({lit(lr)}),.epsilon_i({lit(eps)}),',
        '.done_o,.z_o,.h_o,.eh_o,.ez_o,.back_o,.weights_o,.first_o,.second_o,.gradients_o,.beta_power_o);',
        'always @(posedge clk)begin cycles<=cycles+1;if(cycles>200000)$fatal(1,"tile timeout");end',
        'initial begin repeat(3)@(negedge clk);rst_n=1;']
    def check(expr,value,width=64):
        nonlocal checks
        lines.append(f'if({expr}!=={width}\'h{value&((1<<width)-1):0{width//4}x})$fatal(1,"{expr} mismatch");');checks+=1
    for i,value in enumerate(w):lines.append(f'@(negedge clk);cfg_we=1;cfg_index={i};cfg_value={lit(value)};@(negedge clk);cfg_we=0;')
    learn_cycles=[]
    for step in range(updates):
        pre=[q.encode(float(x)) for x in rng.normal(0,.5,fanin)]
        for i,value in enumerate(pre):lines.append(f'pre_i[{i}]={lit(value)};')
        lines += ['@(negedge clk);forward_i=1;@(negedge clk);forward_i=0;while(!done_o)@(negedge clk);']
        z=q.rounded((w[-1]<<q.frac)+sum(a*b for a,b in zip(w[:-1],pre)))
        check('z_o',z);check('h_o',z if z>0 else q.mul(z,slope))
        # Two error ticks exercise the old-bank synchronous propagation rule.
        error=q.encode(((-1)**step)*(1e-7 if step<2 else .15+.03*step));ez=q.mul(error,q.one if z>0 else slope)
        lines += [f'error_target_i={lit(error)};',
            '@(negedge clk);error_i=1;@(negedge clk);error_i=0;@(negedge clk);error_i=1;@(negedge clk);error_i=0;']
        check('ez_o',ez)
        lines += ['@(negedge clk);backward_i=1;@(negedge clk);backward_i=0;while(!done_o)@(negedge clk);']
        for i in range(fanin):check(f'back_o[{i}]',w[i]*ez,128)
        bp=q.mul(bp,beta);grad=[q.mul(ez,x) for x in [*pre,q.one]]
        for i,g in enumerate(grad):
            v[i]=(beta*v[i]+(q.one-beta)*g*g+(1<<(q.frac-1)))>>q.frac
            den=q.add(q.root((v[i]<<q.frac)//(q.one-bp)),eps)
            w[i]=q.add(w[i],-q.mul(lr,q.div(g,den)))
        lines += ['@(negedge clk);learn_start=cycles;learn_i=1;@(negedge clk);learn_i=0;while(!done_o)@(negedge clk);',
            f'$display("LEARN_CYCLES {step} %0d",cycles-learn_start);']
        for i in range(fanin+1):
            check(f'weights_o[{i}]',w[i]);check(f'first_o[{i}]',grad[i]);check(f'gradients_o[{i}]',grad[i]);check(f'second_o[{i}]',v[i],128)
        check('beta_power_o',bp)
    lines += [f'$display("PASS serialized tile {checks} checks {updates} updates");$finish;end endmodule']
    tb=output/'tile_tb.sv';tb.write_text('\n'.join(lines)+'\n')
    sources=[]
    for name in ('avg_fixed_pkg.sv','avg_neuron_tile.sv'):
        dest=output/name;shutil.copyfile(emit_avg_rtl()/name,dest);sources.append(dest)
    if converted:
        # sv2v also converts the testbench array connections and assertions.
        verilog=output/'tile_converted.v'
        conversion=subprocess.run(['sv2v','--define=AVG_FRAC=40','--top=tb',*[str(p) for p in sources],str(tb)],capture_output=True,text=True,timeout=60)
        (output/'conversion.log').write_text(conversion.stderr)
        if conversion.returncode:raise RuntimeError('Tile conversion failed')
        verilog.write_text(conversion.stdout)
        command=['iverilog','-g2012','-s','tb','-o',str(output/'tile_sim'),str(verilog)]
        execute=['vvp',str(output/'tile_sim')]
    else:
        command=['verilator','--binary','--timing','--assert','--top-module','tb','-j','4','-DAVG_FRAC=40','--Mdir',str(output/'obj'),*[str(p) for p in sources],str(tb)]
        execute=[str(output/'obj/Vtb')]
    start=time.monotonic();compiled=subprocess.run(command,capture_output=True,text=True,timeout=120,env={**os.environ,'LC_ALL':'C','LANG':'C'})
    (output/'tile_compile.log').write_text(compiled.stdout+compiled.stderr)
    if compiled.returncode:raise RuntimeError('Tile compile failed: '+str(output/'tile_compile.log'))
    simulated=subprocess.run(execute,capture_output=True,text=True,timeout=60)
    (output/'tile_simulation.log').write_text(simulated.stdout+simulated.stderr)
    learn_cycles=[int(line.split()[-1]) for line in simulated.stdout.splitlines() if line.startswith('LEARN_CYCLES')]
    report={'passed':simulated.returncode==0 and 'PASS serialized tile' in simulated.stdout,'fanin':fanin,'parameters':fanin+1,
        'updates':updates,'exact_checks':checks,'learn_cycles':learn_cycles,'converted':converted,'elapsed_seconds':time.monotonic()-start,
        'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [*sources,tb]},'command':command}
    (output/'tile_audit.json').write_text(json.dumps(report,indent=2)+'\n');return report


class test_avg_serial_math_Tests(unittest.TestCase):
    @unittest.skipUnless(shutil.which('iverilog') and shutil.which('vvp'),'Icarus is required for iterative RTL verification')
    def test_integer_boundaries_operand_capture_and_reset(self):
        with tempfile.TemporaryDirectory() as directory:
            report=avg_serial_math_verify(Path(directory))
            self.assertTrue(report['passed'])



# Consolidated AVG tools.
avg_tile_bridge_SOURCES = [ROOT / 'runs/avg_rtl_sources' / name for name in ('avg_fixed_pkg.sv', 'avg_neuron_tile.sv', 'avg_feature_block.sv')]

avg_tile_bridge_TOLERANCES = {'forward_atol': 1e-07, 'error_atol': 1e-07, 'gradient_relative_l2': 1e-05, 'gradient_atol': 1e-07, 'weight_atol': 1e-07, 'moment_atol': 1e-07}

class avg_tile_bridge_Fixed:

    def __init__(self, frac=48):
        if not 16 <= frac <= 48:
            raise ValueError('Require 16..48 fractional bits in signed 64-bit state')
        (self.frac, self.one, self.saturations) = (frac, 1 << frac, 0)

    def sat(self, n):
        limit = max(-(1 << 63), min((1 << 63) - 1, int(n)))
        self.saturations += limit != n
        return limit

    def encode(self, value):
        n = float(value) * self.one
        return self.sat(math.floor(n + 0.5) if n >= 0 else -math.floor(-n + 0.5))

    def decode(self, n):
        return n / self.one

    def rounded(self, wide):
        if not -(1 << 127) <= wide < 1 << 127:
            raise OverflowError('128-bit accumulator overflow')
        n = abs(wide) + (1 << self.frac - 1) >> self.frac
        return self.sat(-n if wide < 0 else n)

    def mul(self, a, b):
        return self.rounded(a * b)

    def div(self, a, b):
        if b == 0:
            raise ZeroDivisionError('fixed-point divisor')
        n = (abs(a) << self.frac) // abs(b)
        return self.sat(-n if (a < 0) != (b < 0) else n)

    def add(self, a, b):
        return self.sat(a + b)

    def root(self, raw):
        if not 0 <= raw < 1 << 127:
            raise OverflowError('norm accumulator overflow')
        return self.sat(math.isqrt(raw))

class avg_tile_bridge_FeatureModel:
    """Owner-local state, wide edge products, synchronous eta=1 PC ticks.

    params contains the two feature layers only. beta1=0 is a hard contract.
    The denominator error follows a stable explicit operation decomposition;
    float comparison tests numerical equivalence, not float bitwise identity.
    """

    def __init__(self, params, fixed, lr):
        self.q = fixed
        self.h = len(params['features.0.bias'])
        self.inputs = params['features.0.weight'].shape[1]
        self.w = []
        for layer in (0, 2):
            self.w.append([[fixed.encode(v) for v in row] + [fixed.encode(b)] for (row, b) in zip(params[f'features.{layer}.weight'], params[f'features.{layer}.bias'])])
        self.m = [[[0] * len(row) for row in layer] for layer in self.w]
        self.v = [[[0] * len(row) for row in layer] for layer in self.w]
        self.g = [[[0] * len(row) for row in layer] for layer in self.w]
        self.bp = fixed.one
        (self.lr, self.beta2) = (fixed.encode(lr), fixed.encode(0.999))
        (self.slope, self.floor) = (fixed.encode(0.01), fixed.encode(1e-08))
        self.epsilon = fixed.encode(1e-08)
        if not self.floor or not self.epsilon:
            raise ValueError('Format cannot represent norm floor/Adam epsilon')
        self.updates = 0

    def forward(self, inputs, boundary, *, encoded=False):
        q = self.q
        self.pre = [list(inputs) if encoded else [q.encode(v) for v in inputs]]
        self.boundary = list(boundary) if encoded else [q.encode(v) for v in boundary]
        (self.z, self.hv) = ([], [])
        for layer in range(2):
            z = [q.rounded((row[-1] << q.frac) + sum((a * b for (a, b) in zip(row[:-1], self.pre[layer])))) for row in self.w[layer]]
            h = [v if v > 0 else q.mul(v, self.slope) for v in z]
            self.z.append(z)
            self.hv.append(h)
            if layer == 0:
                self.pre.append(h)
        self.norm = q.root(sum((v * v for v in self.hv[1])))
        self.denom = max(self.norm, self.floor)
        self.y = [q.div(v, self.denom) for v in self.hv[1]]
        (self.eh, self.ez) = ([[0] * self.h for _ in range(2)], [[0] * self.h for _ in range(2)])
        self.ed = self.en = 0

    def tick(self):
        q = self.q
        target0 = [q.rounded(sum((self.w[1][j][i] * self.ez[1][j] for j in range(self.h)))) for i in range(self.h)]
        target1 = [q.add(q.div(e, self.denom), q.mul(self.en, q.div(h, self.norm) if self.norm else 0)) for (e, h) in zip(self.boundary, self.hv[1])]
        newez = [[q.mul(e, q.one if z > 0 else self.slope) for (e, z) in zip(errors, zs)] for (errors, zs) in zip(self.eh, self.z)]
        ed = q.sat(-sum((q.div(q.mul(e, q.div(h, self.denom)), self.denom) for (e, h) in zip(self.boundary, self.hv[1]))))
        self.en = self.ed if self.norm >= self.floor else 0
        (self.ed, self.eh, self.ez) = (ed, [target0, target1], newez)

    def learn(self):
        q = self.q
        self.bp = q.mul(self.bp, self.beta2)
        for l in range(2):
            for n in range(self.h):
                for i in range(len(self.w[l][n])):
                    pre = q.one if i == len(self.w[l][n]) - 1 else self.pre[l][i]
                    g = q.mul(self.ez[l][n], pre)
                    mix = self.beta2 * self.v[l][n][i] + (q.one - self.beta2) * g * g
                    v = mix + (1 << q.frac - 1) >> q.frac
                    vh = (v << q.frac) // (q.one - self.bp)
                    denominator = q.add(q.root(vh), self.epsilon)
                    delta = q.mul(self.lr, q.div(g, denominator))
                    (self.g[l][n][i], self.m[l][n][i], self.v[l][n][i]) = (g, g, v)
                    self.w[l][n][i] = q.add(self.w[l][n][i], -delta)
        self.updates += 1

    def tensors(self, bank='w'):
        result = {}
        for (l, layer) in enumerate(getattr(self, bank)):
            values = torch.tensor([[float(v) for v in row] for row in layer], dtype=torch.float64) / float(self.q.one ** 2 if bank == 'v' else self.q.one)
            result[f'features.{2 * l}.weight'] = values[:, :-1].clone()
            result[f'features.{2 * l}.bias'] = values[:, -1].clone()
        return result

def avg_tile_bridge_literal(n):
    return f"64'sh{n & (1 << 64) - 1:016x}"

class avg_tile_bridge_Bench:

    def __init__(self, hidden, obs, action, q):
        self.expected = []
        self.groups = {}
        self.lines = ['`timescale 1ns/1ps', 'module tb;', 'import avg_fixed_pkg::*;', 'logic clk=0,rst_n=0; always #5 clk=~clk;', 'integer checks=0,cycles=0;', 'always @(posedge clk) begin cycles<=cycles+1; if(cycles>2000000)$fatal(1,"timeout"); end', 'task automatic checkexpected(input wide_t got,want,input string label);', '/* verilator no_inline_task */', 'if(got!==want)$fatal(1,"%s got=%h want=%h",label,got,want);', 'endtask']
        for (role, ni) in [('actor', obs), ('critic', obs + action)]:
            self.lines += [f'logic {role}_cfg=0,{role}_fwd=0,{role}_tick=0,{role}_learn=0,{role}_busy,{role}_done;', f'integer {role}_layer=0,{role}_neuron=0,{role}_index=0;', f'q_t {role}_cfgvalue=0,{role}_x[{ni}],{role}_boundary[{hidden}],{role}_y[{hidden}];', f'avg_feature_block #(.INPUTS({ni}),.HIDDEN({hidden})) {role}(', f'.clk,.rst_n,.cfg_we({role}_cfg),.cfg_layer({role}_layer),.cfg_neuron({role}_neuron),', f'.cfg_index({role}_index),.cfg_value({role}_cfgvalue),', f'.forward_i({role}_fwd),.tick_i({role}_tick),.learn_i({role}_learn),', f'.inputs_i({role}_x),.boundary_i({role}_boundary),', f'.slope_i({avg_tile_bridge_literal(q.encode(0.01))}),.floor_i({avg_tile_bridge_literal(q.encode(1e-08))}),', f'.beta2_i({avg_tile_bridge_literal(q.encode(0.999))}),.epsilon_i({avg_tile_bridge_literal(q.encode(1e-08))}),', f".lr_i({avg_tile_bridge_literal(q.encode(1.1e-05 if role == 'actor' else 7.7e-05))}),", f'.busy_o({role}_busy),.done_o({role}_done),.normalized_o({role}_y),.input_error_o());']
        self.lines += ['initial begin repeat(3)@(negedge clk);rst_n=1;']

    def check(self, path, value):
        self.expected.append(value & (1 << 128) - 1)
        self.group_paths.append(path)

    def start_group(self, name):
        (self.group_name, self.group_paths) = (name, [])

    def end_group(self):
        if self.group_name in self.groups:
            assert self.groups[self.group_name] == self.group_paths
        self.groups[self.group_name] = self.group_paths
        self.lines.append(f'{self.group_name}();')

    def pulse(self, role, signal):
        self.lines += [f'@(negedge clk);{role}_{signal}=1;', f'@(negedge clk);{role}_{signal}=0;', f'while(!{role}_done)@(negedge clk);']

    def configure(self, role, model):
        for (l, layer) in enumerate(model.w):
            for (n, row) in enumerate(layer):
                for (i, value) in enumerate(row):
                    self.lines.append(f'@(negedge clk);{role}_cfg=1;{role}_layer={l};{role}_neuron={n};{role}_index={i};{role}_cfgvalue={avg_tile_bridge_literal(value)};')
        self.lines.append(f'@(negedge clk);{role}_cfg=0;')

    def forward(self, role, model):
        self.start_group(f'check_{role}_forward')
        for (i, v) in enumerate(model.pre[0]):
            self.lines.append(f'{role}_x[{i}]={avg_tile_bridge_literal(v)};')
        for (i, v) in enumerate(model.boundary):
            self.lines.append(f'{role}_boundary[{i}]={avg_tile_bridge_literal(v)};')
        self.pulse(role, 'fwd')
        for l in range(2):
            for i in range(model.h):
                self.check(f'{role}.z{l}[{i}]', model.z[l][i])
                self.check(f'{role}.h{l}[{i}]', model.hv[l][i])
        for (i, v) in enumerate(model.y):
            self.check(f'{role}_y[{i}]', v)
        self.check(f'{role}.norm_q', model.norm)
        self.check(f'{role}.denom_q', model.denom)
        self.end_group()

    def errors(self, role, model):
        self.start_group(f'check_{role}_errors')
        self.pulse(role, 'tick')
        for l in range(2):
            for i in range(model.h):
                self.check(f'{role}.eh{l}[{i}]', model.eh[l][i])
                self.check(f'{role}.ez{l}[{i}]', model.ez[l][i])
        self.check(f'{role}.ed_q', model.ed)
        self.check(f'{role}.en_q', model.en)
        self.end_group()

    def learned(self, role, model):
        self.start_group(f'check_{role}_learned')
        self.pulse(role, 'learn')
        for bank in ('w', 'm', 'v', 'g'):
            for (l, layer) in enumerate(getattr(model, bank)):
                for (n, row) in enumerate(layer):
                    for (i, v) in enumerate(row):
                        self.check(f'{role}.{bank}{l}[{n}][{i}]', v)
        for l in range(2):
            for n in range(model.h):
                self.check(f'{role}.bp{l}[{n}]', model.bp)
        self.end_group()

    def write(self, path):
        vectors = path.parent / 'expected.mem'
        vectors.write_text('\n'.join((f'{v:032x}' for v in self.expected)) + '\n')
        tasks = []
        for (name, paths) in self.groups.items():
            tasks.append(f'task automatic {name};')
            tasks += [f'''checkexpected(wide_t'({p}),expected[checks],"{p}");checks=checks+1;''' for p in paths]
            tasks.append('endtask')
        lines = [f'wide_t expected [{len(self.expected)}];' if line == 'integer checks=0,cycles=0;' else line for line in self.lines]
        lines.insert(4, 'integer checks=0,cycles=0;')
        lines = [line.replace('initial begin repeat(3)', f'initial begin $readmemh("{vectors}",expected); repeat(3)') for line in lines]
        path.write_text('\n'.join(lines + ['$display("PASS AVG two-network feature tiles checks=%0d cycles=%0d",checks,cycles);$finish;end', *tasks, 'endmodule']) + '\n')

def avg_tile_bridge_comparison(actual, expected):
    (a, b) = (torch.as_tensor(actual, dtype=torch.float64), torch.as_tensor(expected, dtype=torch.float64))
    diff = a - b
    norm = float(b.norm())
    return {'max_abs': float(diff.abs().max()), 'relative_l2': float(diff.norm()) / norm if norm else None}

def avg_tile_bridge_run(output, *, hidden=8, obs=17, action=6, updates=16, frac=48, seed=7, verilate=True, fixture=None):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'audit.json').exists() or (output / 'build.log').exists():
        raise FileExistsError('Preserve completed evidence; choose a new output directory')
    source_snapshot = output / 'main_flow.py'
    shutil.copyfile(Path(__file__), source_snapshot)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    captured = None
    if fixture is not None:
        captured = torch.load(fixture, map_location='cpu', weights_only=True)
        hidden = captured['config']['hidden_units']
        (obs, action) = (captured['config']['obs_dim'], captured['config']['action_dim'])
    agent = AVG(AVGConfig(obs_dim=obs, action_dim=action, hidden_units=hidden)) if captured is None else None
    rng = np.random.default_rng(seed)
    q = avg_tile_bridge_Fixed(frac)
    bench = avg_tile_bridge_Bench(hidden, obs, action, q) if verilate else None
    (history, models, ownership) = ([], {}, [])
    start = time.monotonic()
    for (role, ni, lr) in [('actor', obs, 1.1e-05), ('critic', obs + action, 7.7e-05)]:
        state = getattr(agent, role).state_dict() if captured is None else captured['before'][role]
        params = {k: v.detach().double().clone() for (k, v) in state.items() if k.startswith('features.')}
        model = avg_tile_bridge_FeatureModel(params, q, lr)
        models[role] = model
        if bench:
            bench.configure(role, model)
        float_params = {k: torch.nn.Parameter(v.clone()) for (k, v) in params.items()}
        optimizer = torch.optim.Adam(float_params.values(), lr=lr, betas=(0.0, 0.999))
        for (l, fan) in [(0, ni), (1, hidden)]:
            for n in range(hidden):
                ownership.append({'role': role, 'layer': l, 'neuron': n, 'instance': f'tb.{role}.neurons[{n}].layer{l}', 'fanin': fan, 'parameters': fan + 1, 'banks': ['weight', 'first_moment', 'second_moment', 'gradient'], 'parameter_slots': [{'source': i if i < fan else 'bias', 'slot': i} for i in range(fan + 1)]})
        for step in range(1, updates + 1):
            x = rng.normal(0, 0.5, ni)
            boundary = rng.normal(0, 0.2, hidden)
            if captured is not None and step == 1:
                fixture_case = avg_pc_features_fixture_case
                (first, _) = fixture_case(captured, 'actor_current' if role == 'actor' else 'critic_current')
                x = first.inputs.flatten().double().numpy()
                boundary = first.boundary.flatten().double().numpy()
            model.forward(x, boundary)
            if bench:
                bench.forward(role, model)
            reference = avg_pc_features_FixedPredictionFeatures(torch.tensor(x).reshape(1, -1), float_params, torch.tensor(boundary).reshape(1, -1))
            forward = avg_tile_bridge_comparison([q.decode(v) for v in model.y], reference.predictions['normalized_features'].flatten())
            error_max = 0.0
            for _ in range(8):
                model.tick()
                if bench:
                    bench.errors(role, model)
                reference.tick(1.0)
                for (l, keys) in [(0, ('features_0', 'features_1')), (1, ('features_2', 'features_3'))]:
                    for (bank, key) in [('ez', keys[0]), ('eh', keys[1])]:
                        error_max = max(error_max, avg_tile_bridge_comparison([q.decode(v) for v in getattr(model, bank)[l]], reference.errors[key].flatten())['max_abs'])
            expected_gradients = reference.gradients()
            model.learn()
            if bench:
                bench.learned(role, model)
            gradients = [avg_tile_bridge_comparison(v, expected_gradients[k]) for (k, v) in model.tensors('g').items()]
            optimizer.zero_grad()
            for (k, p) in float_params.items():
                p.grad = expected_gradients[k].clone()
            optimizer.step()
            weights = max((avg_tile_bridge_comparison(v, float_params[k].detach())['max_abs'] for (k, v) in model.tensors().items()))
            moments = 0.0
            for (bank, name) in [('m', 'exp_avg'), ('v', 'exp_avg_sq')]:
                moments = max(moments, max((avg_tile_bridge_comparison(v, optimizer.state[float_params[k]][name])['max_abs'] for (k, v) in model.tensors(bank).items())))
            passed = forward['max_abs'] <= avg_tile_bridge_TOLERANCES['forward_atol'] and error_max <= avg_tile_bridge_TOLERANCES['error_atol'] and all((g['max_abs'] <= avg_tile_bridge_TOLERANCES['gradient_atol'] and (g['relative_l2'] is None or g['relative_l2'] <= avg_tile_bridge_TOLERANCES['gradient_relative_l2']) for g in gradients)) and (weights <= avg_tile_bridge_TOLERANCES['weight_atol']) and (moments <= avg_tile_bridge_TOLERANCES['moment_atol'])
            history.append({'role': role, 'update': step, 'passed': passed, 'forward': forward, 'error_max_abs': error_max, 'gradient_max_abs': max((g['max_abs'] for g in gradients)), 'gradient_max_relative_l2': max((g['relative_l2'] or 0 for g in gradients)), 'weight_max_abs': weights, 'moment_max_abs': moments})
    tb = output / 'tb.sv'
    if bench:
        bench.write(tb)
    else:
        tb.write_text('// Python-only numerical audit; no RTL testbench generated.\n')
    (output / 'ownership.json').write_text(json.dumps({'neurons': ownership}, indent=2) + '\n')
    snapshot_dir = output / 'rtl'
    snapshot_dir.mkdir(exist_ok=True)
    build_sources = []
    for source in avg_tile_bridge_SOURCES:
        dest = snapshot_dir / source.name
        shutil.copyfile(source, dest)
        build_sources.append(dest)
    rtl = {'status': 'not_run'}
    if verilate:
        if not shutil.which('verilator'):
            raise RuntimeError('Verilator is required; use --python-only for a labeled numeric audit')
        env = {**os.environ, 'LC_ALL': 'C', 'LANG': 'C'}
        command = ['verilator', '--binary', '--timing', '--assert', '--top-module', 'tb', '-j', '2', '--output-groups', '0', f'-DAVG_FRAC={frac}', '-CFLAGS', '-O0', '--Mdir', str(output / 'obj'), *[str(p) for p in build_sources], str(tb)]
        with (output / 'build.log').open('w') as log:
            built = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env)
        rtl = {'status': 'build_failed', 'build_command': command, 'returncode': built.returncode}
        if built.returncode == 0:
            result = subprocess.run([str(output / 'obj/Vtb')], capture_output=True, text=True, env=env)
            (output / 'simulation.log').write_text(result.stdout + result.stderr)
            passed = result.returncode == 0 and 'PASS AVG two-network feature tiles' in result.stdout
            rtl = {'status': 'passed' if passed else 'simulation_failed', 'output': result.stdout.strip(), 'build_command': command, 'returncode': result.returncode}
    hashed = [source_snapshot, *build_sources, tb, output / 'ownership.json']
    if bench:
        hashed.append(output / 'expected.mem')
    report = {'schema': 'avg-two-network-feature-tiles-v1', 'scope': 'Actor/critic feature blocks with supplied normalized-feature error boundaries; NOT full AVG learning', 'passed': all((h['passed'] for h in history)) and q.saturations == 0 and (not verilate or rtl['status'] == 'passed'), 'hidden': hidden, 'observation_dim': obs, 'action_dim': action, 'seed': seed, 'updates_per_role': updates, 'pc_ticks_per_update': 8, 'eta': 1, 'beta1': 0, 'beta2': 0.999, 'inputs': 'Seeded diagnostic inputs and feature-loss boundaries; not an environment rollout', 'fixture': None if fixture is None else {'path': str(fixture), 'sha256': hashlib.sha256(Path(fixture).read_bytes()).hexdigest(), 'use': 'Initial feature weights and first input/error boundary; subsequent steps diagnostic'}, 'numeric': {'state_bits': 64, 'fraction_bits': frac, 'accumulator_bits': 128, 'second_moment_bits': 128, 'second_moment_fraction_bits': 2 * frac, 'multiply_rounding': 'nearest, ties away from zero', 'divide_rounding': 'toward zero', 'sqrt_rounding': 'floor', 'overflow': 'signed saturation; any saturation fails this audit', 'forward_and_backward_accumulation': 'full products, one rounding at receiving neuron'}, 'tolerances': avg_tile_bridge_TOLERANCES, 'saturations': q.saturations, 'history': history, 'rtl': rtl, 'neuron_tiles': len(ownership), 'elapsed_seconds': time.monotonic() - start, 'hashes': {str(p.relative_to(ROOT) if p.is_relative_to(ROOT) else p): hashlib.sha256(p.read_bytes()).hexdigest() for p in hashed}, 'limitations': ['Functional division/sqrt and local Adam arithmetic are not area/timing optimized.', 'Normalization reduction has explicit wiring; physical ownership/layout not verified.', 'No heads, Gaussian sampling, likelihood, full-loss graph, or TD scaler in RTL.', 'No full-size Walker RTL, gait acquisition, synthesis or physical signoff claim.']}
    (output / 'audit.json').write_text(json.dumps(report, indent=2) + '\n')
    return report

def avg_tile_bridge_main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'runs/avg_two_network_tiles')
    parser.add_argument('--hidden', type=int, default=8)
    parser.add_argument('--updates', type=int, default=16)
    parser.add_argument('--frac', type=int, default=48)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--python-only', action='store_true')
    parser.add_argument('--fixture', type=Path, help='Use captured actor/critic feature sizes/weights and first boundaries')
    args = parser.parse_args()
    if args.hidden < 1 or args.updates < 1:
        parser.error('hidden and updates must be positive')
    report = avg_tile_bridge_run(args.output, hidden=args.hidden, updates=args.updates, frac=args.frac, seed=args.seed, verilate=not args.python_only, fixture=args.fixture)
    print(json.dumps({k: report[k] for k in ('passed', 'neuron_tiles', 'updates_per_role', 'saturations', 'elapsed_seconds', 'rtl')}, indent=2))
    return 0 if report['passed'] else 1

avg_head_bridge_HEAD_SOURCES = [*avg_tile_bridge_SOURCES, ROOT / 'runs/avg_rtl_sources/avg_network_heads.sv']

class avg_head_bridge_NetworkModel:
    """Integer-only candidate arithmetic; no autograd or reference gradients."""

    def __init__(self, params, role, q):
        if role not in ('actor', 'critic'):
            raise ValueError('Only actor and critic are supported')
        (self.role, self.q) = (role, q)
        self.features = avg_tile_bridge_FeatureModel(params, q, 1.1e-05 if role == 'actor' else 7.7e-05)
        self.names = ('mean', 'log_std') if role == 'actor' else ('value',)
        self.sizes = [len(params[f'{name}.bias']) for name in self.names]
        self.w = []
        for name in self.names:
            self.w += [[q.encode(v) for v in row] + [q.encode(b)] for (row, b) in zip(params[f'{name}.weight'], params[f'{name}.bias'])]
        self.m = [[0] * len(row) for row in self.w]
        self.v = [[0] * len(row) for row in self.w]
        self.g = [[0] * len(row) for row in self.w]
        self.bp = q.one
        self.context_valid = self.errors_valid = False

    def forward(self, x, *, encoded=False):
        q = self.q
        self.features.forward(x, [0] * self.features.h, encoded=encoded)
        self.pre = list(self.features.y)
        self.raw = [q.rounded((row[-1] << q.frac) + sum((a * b for (a, b) in zip(row[:-1], self.pre)))) for row in self.w]
        self.output = [max(-20 * q.one, min(2 * q.one, v)) if self.role == 'actor' and i >= self.sizes[0] else v for (i, v) in enumerate(self.raw)]
        self.head_errors = [0] * len(self.w)
        (self.context_valid, self.errors_valid) = (True, False)

    def propagate(self, output_errors):
        self.propagate_fixed([self.q.encode(v) for v in output_errors])

    def propagate_fixed(self, output_errors):
        if not self.context_valid or self.errors_valid:
            raise ValueError('Propagation requires a fresh forward context')
        if len(output_errors) != len(self.w):
            raise ValueError('Wrong output-error width')
        q = self.q
        self.seed = list(output_errors)
        self.head_errors = [0 if self.role == 'actor' and i >= self.sizes[0] and (not -20 * q.one <= self.raw[i] <= 2 * q.one) else e for (i, e) in enumerate(self.seed)]
        self.features.boundary = [q.rounded(sum((row[i] * e for (row, e) in zip(self.w, self.head_errors)))) for i in range(self.features.h)]
        for _ in range(8):
            self.features.tick()
        self.errors_valid = True

    def learn(self):
        if not self.context_valid or not self.errors_valid:
            raise ValueError('Learning requires settled errors')
        (q, f) = (self.q, self.features)
        f.learn()
        self.bp = q.mul(self.bp, f.beta2)
        for (n, row) in enumerate(self.w):
            for i in range(len(row)):
                g = q.mul(self.head_errors[n], q.one if i == len(row) - 1 else self.pre[i])
                mix = f.beta2 * self.v[n][i] + (q.one - f.beta2) * g * g
                v = mix + (1 << q.frac - 1) >> q.frac
                vh = (v << q.frac) // (q.one - self.bp)
                delta = q.mul(f.lr, q.div(g, q.add(q.root(vh), f.epsilon)))
                (self.g[n][i], self.m[n][i], self.v[n][i]) = (g, g, v)
                self.w[n][i] = q.add(self.w[n][i], -delta)
        self.context_valid = self.errors_valid = False

    def tensors(self, bank='w'):
        result = self.features.tensors(bank)
        start = 0
        for (name, size) in zip(self.names, self.sizes):
            array = torch.tensor([[float(v) for v in row] for row in getattr(self, bank)[start:start + size]], dtype=torch.float64)
            array /= float(self.q.one ** 2 if bank == 'v' else self.q.one)
            (result[f'{name}.weight'], result[f'{name}.bias']) = (array[:, :-1].clone(), array[:, -1].clone())
            start += size
        return result

def avg_head_bridge_float_graph(params, role, x):
    """Independent differentiable reference, used only by the audit."""
    z0 = F.linear(x, params['features.0.weight'], params['features.0.bias'])
    h0 = F.leaky_relu(z0, 0.01)
    z1 = F.linear(h0, params['features.2.weight'], params['features.2.bias'])
    h1 = F.leaky_relu(z1, 0.01)
    normalized = h1 / h1.norm().clamp_min(1e-08)
    if role == 'actor':
        mean = F.linear(normalized, params['mean.weight'], params['mean.bias'])
        raw = F.linear(normalized, params['log_std.weight'], params['log_std.bias'])
        output = torch.cat((mean, raw.clamp(-20.0, 2.0)))
    else:
        output = F.linear(normalized, params['value.weight'], params['value.bias'])
    return (output, {'normalized': normalized, 'z0': z0, 'h0': h0, 'z1': z1, 'h1': h1})

class avg_head_bridge_HeadBench(avg_tile_bridge_Bench):

    def __init__(self, hidden, obs, action, q):
        super().__init__(hidden, obs, action, q)
        first = next((i for (i, line) in enumerate(self.lines) if line.startswith('logic actor_cfg')))
        self.lines = self.lines[:first]
        for (role, ni, no) in [('actor', obs, 2 * action), ('critic', obs + action, 1)]:
            self.lines += [f'logic {role}_cfg=0,{role}_fwd=0,{role}_tick=0,{role}_learn=0,{role}_busy,{role}_done;', f'integer {role}_layer=0,{role}_neuron=0,{role}_index=0;', f'q_t {role}_cfgvalue=0,{role}_x[{ni}],{role}_boundary[{no}],{role}_y[{no}];', f"avg_network_heads #(.INPUTS({ni}),.HIDDEN({hidden}),.ACTIONS({action}),.ACTOR({int(role == 'actor')})) {role}(", f'.clk,.rst_n,.cfg_we({role}_cfg),.cfg_layer({role}_layer),.cfg_neuron({role}_neuron),', f'.cfg_index({role}_index),.cfg_value({role}_cfgvalue),', f'.forward_i({role}_fwd),.propagate_i({role}_tick),.learn_i({role}_learn),', f'.inputs_i({role}_x),.output_error_i({role}_boundary),', f'.slope_i({avg_tile_bridge_literal(q.encode(0.01))}),.floor_i({avg_tile_bridge_literal(q.encode(1e-08))}),', f'.beta2_i({avg_tile_bridge_literal(q.encode(0.999))}),.epsilon_i({avg_tile_bridge_literal(q.encode(1e-08))}),', f".lr_i({avg_tile_bridge_literal(q.encode(1.1e-05 if role == 'actor' else 7.7e-05))}),", f'.busy_o({role}_busy),.done_o({role}_done),.outputs_o({role}_y),.input_error_o());']
        self.lines += ['initial begin repeat(3)@(negedge clk);rst_n=1;']

    def configure(self, role, model):
        super().configure(role, model.features)
        for (n, row) in enumerate(model.w):
            for (i, v) in enumerate(row):
                self.lines.append(f'@(negedge clk);{role}_cfg=1;{role}_layer=2;{role}_neuron={n};{role}_index={i};{role}_cfgvalue={avg_tile_bridge_literal(v)};')
        self.lines.append(f'@(negedge clk);{role}_cfg=0;')

    def forward(self, role, model):
        self.start_group(f'check_{role}_forward')
        f = model.features
        for (i, v) in enumerate(f.pre[0]):
            self.lines.append(f'{role}_x[{i}]={avg_tile_bridge_literal(v)};')
        self.pulse(role, 'fwd')
        for l in range(2):
            for n in range(f.h):
                self.check(f'{role}.features.z{l}[{n}]', f.z[l][n])
                self.check(f'{role}.features.h{l}[{n}]', f.hv[l][n])
        for (n, v) in enumerate(f.y):
            self.check(f'{role}.normalized[{n}]', v)
        for (n, v) in enumerate(model.raw):
            self.check(f'{role}.raw[{n}]', v)
            self.check(f'{role}_y[{n}]', model.output[n])
        self.end_group()

    def propagated(self, role, model):
        self.start_group(f'check_{role}_propagated')
        for (i, v) in enumerate(model.seed):
            self.lines.append(f'{role}_boundary[{i}]={avg_tile_bridge_literal(v)};')
        self.pulse(role, 'tick')
        f = model.features
        for (n, v) in enumerate(model.head_errors):
            self.check(f'{role}.head_eh[{n}]', v)
            self.check(f'{role}.head_ez[{n}]', v)
        for (n, v) in enumerate(f.boundary):
            self.check(f'{role}.feature_boundary[{n}]', v)
        for l in range(2):
            for n in range(f.h):
                self.check(f'{role}.features.eh{l}[{n}]', f.eh[l][n])
                self.check(f'{role}.features.ez{l}[{n}]', f.ez[l][n])
        self.check(f'{role}.features.ed_q', f.ed)
        self.check(f'{role}.features.en_q', f.en)
        self.end_group()

    def state(self, role, model, learn):
        self.start_group(f'check_{role}_state')
        if learn:
            self.pulse(role, 'learn')
        f = model.features
        for bank in ('w', 'm', 'v', 'g'):
            for (l, layer) in enumerate(getattr(f, bank)):
                for (n, row) in enumerate(layer):
                    for (i, v) in enumerate(row):
                        self.check(f'{role}.features.{bank}{l}[{n}][{i}]', v)
            for (n, row) in enumerate(getattr(model, bank)):
                for (i, v) in enumerate(row):
                    self.check(f'{role}.h{bank}[{n}][{i}]', v)
        for l in range(2):
            for n in range(f.h):
                self.check(f'{role}.features.bp{l}[{n}]', f.bp)
        for n in range(len(model.w)):
            self.check(f'{role}.hbp[{n}]', model.bp)
        self.end_group()

    def write(self, path):
        super().write(path)
        text = path.read_text().replace('PASS AVG two-network feature tiles', 'PASS AVG network heads')
        text = text.replace('$display("PASS AVG network heads', f'assert(checks=={len(self.expected)})else $fatal(1,"check count");$display("PASS AVG network heads')
        path.write_text(text)

def avg_head_bridge_clamp_cases(bench, state, q, hidden, obs, action):
    """Independent reset diagnostics, including both inclusive clamp edges."""
    reports = []
    for pair in [(-21.0, -20.0), (2.0, 3.0), (-19.5, 1.5)]:
        params = {k: torch.nn.Parameter(v.detach().double().clone()) for (k, v) in state.items()}
        with torch.no_grad():
            params['log_std.weight'].zero_()
            params['log_std.bias'].copy_(torch.tensor([pair[i % 2] for i in range(action)]))
            params['mean.bias'].fill_(-0.3)
        model = avg_head_bridge_NetworkModel(params, 'actor', q)
        if bench:
            bench.lines.append('@(negedge clk);rst_n=0;repeat(3)@(negedge clk);rst_n=1;')
            bench.configure('actor', model)
        x = np.linspace(-0.3, 0.4, obs)
        errors = np.array([0.2 if i % 2 else -0.1 for i in range(2 * action)])
        model.forward(x)
        if bench:
            bench.forward('actor', model)
        (value, _) = avg_head_bridge_float_graph(params, 'actor', torch.tensor(x, dtype=torch.float64))
        gradients = torch.autograd.grad((value * torch.tensor(errors)).sum(), tuple(params.values()))
        expected = dict(zip(params, gradients))
        forward = avg_tile_bridge_comparison([q.decode(v) for v in model.output], value.detach())['max_abs']
        model.propagate(errors)
        if bench:
            bench.propagated('actor', model)
        model.learn()
        if bench:
            bench.state('actor', model, True)
        checks = [avg_tile_bridge_comparison(v, expected[k]) for (k, v) in model.tensors('g').items()]
        optimizer = torch.optim.Adam(params.values(), lr=1.1e-05, betas=(0.0, 0.999))
        for (k, p) in params.items():
            p.grad = expected[k]
        optimizer.step()
        weight = max((avg_tile_bridge_comparison(v, params[k].detach())['max_abs'] for (k, v) in model.tensors().items()))
        grad = max((c['max_abs'] for c in checks))
        reports.append({'initial_log_variance_bias_pair': pair, 'independent_reset': True, 'forward_max_abs': forward, 'gradient_max_abs': grad, 'weight_max_abs': weight, 'head_errors': [q.decode(v) for v in model.head_errors], 'passed': forward <= avg_tile_bridge_TOLERANCES['forward_atol'] and grad <= avg_tile_bridge_TOLERANCES['gradient_atol'] and (weight <= avg_tile_bridge_TOLERANCES['weight_atol'])})
    return reports

def avg_head_bridge_run(output, *, hidden=3, obs=3, action=2, steps=12, seed=7, verilate=True, fixture=None):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'audit.json').exists() or (output / 'build.log').exists():
        raise FileExistsError('Choose a fresh output directory; preserve completed evidence')
    start = time.monotonic()
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    captured = torch.load(fixture, map_location='cpu', weights_only=True) if fixture else None
    if captured:
        hidden = captured['config']['hidden_units']
        (obs, action) = (captured['config']['obs_dim'], captured['config']['action_dim'])
    agent = AVG(AVGConfig(obs_dim=obs, action_dim=action, hidden_units=hidden)) if not captured else None
    rng = np.random.default_rng(seed)
    q = avg_tile_bridge_Fixed()
    bench = avg_head_bridge_HeadBench(hidden, obs, action, q) if verilate else None
    (history, owners) = ([], [])
    snapshots = []
    for source in [Path(__file__), ROOT / 'scripts/main_flow.py', ROOT / 'scripts/avg_replication.py', *avg_head_bridge_HEAD_SOURCES]:
        dest = output / ('rtl' if source.suffix == '.sv' else 'sources') / source.name
        dest.parent.mkdir(exist_ok=True)
        shutil.copyfile(source, dest)
        snapshots.append(dest)
    for (role, ni, lr) in [('actor', obs, 1.1e-05), ('critic', obs + action, 7.7e-05)]:
        state = captured['before'][role] if captured else getattr(agent, role).state_dict()
        params = {k: torch.nn.Parameter(v.detach().double().clone()) for (k, v) in state.items()}
        model = avg_head_bridge_NetworkModel(params, role, q)
        if bench:
            bench.configure(role, model)
        optimizer = torch.optim.Adam(params.values(), lr=lr, betas=(0.0, 0.999))
        for (layer, fan, count) in [(0, ni, hidden), (1, hidden, hidden), (2, hidden, len(model.w))]:
            for n in range(count):
                owners.append({'role': role, 'layer': layer, 'neuron': n, 'fanin': fan, 'parameters': fan + 1, 'instance': f'tb.{role}.features.neurons[{n}].layer{layer}' if layer < 2 else f'tb.{role}.heads[{n}].neuron', 'head': None if layer < 2 else 'value' if role == 'critic' else 'mean' if n < action else 'log_variance', 'owned_state': ['weight', 'bias', 'first_moment', 'second_moment', 'gradient', 'forward', 'error']})
        for step in range(1, steps + 1):
            x = rng.normal(0, 0.5, ni)
            errors = rng.normal(0, 0.2, len(model.w))
            if captured and step == 1:
                if role == 'actor':
                    trace = captured['result']['actor_trace']
                    x = captured['transition']['observation'].double().numpy().reshape(-1)
                    errors = torch.cat([trace[k]['gradient'].flatten() for k in ('mean', 'clamped_log_variance')]).double().numpy()
                else:
                    trace = captured['result']['update_trace']['critic_current']
                    x = trace['inputs']['value'].double().numpy().reshape(-1)
                    errors = trace['value']['gradient'].double().numpy().reshape(-1)
            model.forward(x)
            if bench:
                bench.forward(role, model)
            (expected, trace) = avg_head_bridge_float_graph(params, role, torch.tensor(x, dtype=torch.float64))
            names = list(params)
            intermediates = list(trace)
            grads = torch.autograd.grad((expected * torch.tensor(errors)).sum(), [*params.values(), *trace.values()])
            expected_g = dict(zip(names, grads[:len(names)]))
            expected_e = dict(zip(intermediates, grads[len(names):]))
            forward = avg_tile_bridge_comparison([q.decode(v) for v in model.output], expected.detach())
            model.propagate(errors)
            if bench:
                bench.propagated(role, model)
            boundary = avg_tile_bridge_comparison([q.decode(v) for v in model.features.boundary], expected_e['normalized'])
            error_max = boundary['max_abs']
            for l in range(2):
                for (bank, key) in [('ez', f'z{l}'), ('eh', f'h{l}')]:
                    error_max = max(error_max, avg_tile_bridge_comparison([q.decode(v) for v in getattr(model.features, bank)[l]], expected_e[key])['max_abs'])
            learn = not (role == 'critic' and step % 4 == 0)
            if learn:
                model.learn()
                optimizer.zero_grad()
                for (k, p) in params.items():
                    p.grad = expected_g[k].detach().clone()
                optimizer.step()
            if bench:
                bench.state(role, model, learn)
            gradient_checks = [avg_tile_bridge_comparison(v, expected_g[k]) for (k, v) in model.tensors('g').items()] if learn else []
            weight = max((avg_tile_bridge_comparison(v, params[k].detach())['max_abs'] for (k, v) in model.tensors().items()))
            moment = 0.0
            for (bank, name) in [('m', 'exp_avg'), ('v', 'exp_avg_sq')]:
                moment = max(moment, max((avg_tile_bridge_comparison(v, optimizer.state[p][name])['max_abs'] for (k, v) in model.tensors(bank).items() for p in [params[k]])))
            passed = forward['max_abs'] <= avg_tile_bridge_TOLERANCES['forward_atol'] and error_max <= avg_tile_bridge_TOLERANCES['error_atol'] and (weight <= avg_tile_bridge_TOLERANCES['weight_atol']) and (moment <= avg_tile_bridge_TOLERANCES['moment_atol']) and all((g['max_abs'] <= avg_tile_bridge_TOLERANCES['gradient_atol'] and (g['relative_l2'] is None or g['relative_l2'] <= avg_tile_bridge_TOLERANCES['gradient_relative_l2']) for g in gradient_checks))
            history.append({'role': role, 'step': step, 'learn': learn, 'updates': model.features.updates, 'passed': passed, 'forward_max_abs': forward['max_abs'], 'feature_error_max_abs': error_max, 'gradient_max_abs': max((g['max_abs'] for g in gradient_checks), default=0.0), 'gradient_max_relative_l2': max((g['relative_l2'] or 0.0 for g in gradient_checks), default=0.0), 'weight_max_abs': weight, 'moment_max_abs': moment})
    actor_state = captured['before']['actor'] if captured else agent.actor.state_dict()
    corners = avg_head_bridge_clamp_cases(bench, actor_state, q, hidden, obs, action)
    (output / 'ownership.json').write_text(json.dumps(owners, indent=2) + '\n')
    rtl = {'status': 'not_run'}
    if bench:
        tb = output / 'tb.sv'
        bench.write(tb)
        snapshots += [tb, output / 'expected.mem']
        env = {**os.environ, 'LANG': 'C', 'LC_ALL': 'C'}
        command = ['verilator', '--binary', '--timing', '--assert', '--top-module', 'tb', '-j', '4', '--output-groups', '0', '-CFLAGS', '-O0', '--Mdir', str(output / 'obj'), *[str(output / 'rtl' / p.name) for p in avg_head_bridge_HEAD_SOURCES], str(tb)]
        with (output / 'build.log').open('w') as log:
            built = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env)
        rtl = {'status': 'build_failed', 'command': command, 'returncode': built.returncode}
        if not built.returncode:
            sim = subprocess.run([str(output / 'obj/Vtb')], capture_output=True, text=True, env=env)
            (output / 'simulation.log').write_text(sim.stdout + sim.stderr)
            rtl = {'status': 'passed' if not sim.returncode and 'PASS AVG network heads' in sim.stdout else 'simulation_failed', 'command': command, 'returncode': sim.returncode, 'output': sim.stdout}
    snapshots.append(output / 'ownership.json')
    report = {'schema': 'avg-network-heads-v1', 'scope': 'Feature blocks plus actor mean/clamped log-variance and critic value heads; supplied output-loss errors', 'passed': all((h['passed'] for h in [*history, *corners])) and (not q.saturations) and (not bench or rtl['status'] == 'passed'), 'hidden': hidden, 'obs': obs, 'action': action, 'steps_per_role': steps, 'seed': seed, 'tiles': len(owners), 'parameters': sum((o['parameters'] for o in owners)), 'saturations': q.saturations, 'schedule': 'Frozen forward; two linear-head error commits; full-width branch reduction; eight synchronous feature ticks; optional local Adam update', 'tolerances': avg_tile_bridge_TOLERANCES, 'history': history, 'independent_clamp_cases': corners, 'rtl': rtl, 'elapsed_seconds': time.monotonic() - start, 'format': {'value_bits': 64, 'fraction_bits': 48, 'moment_bits': 128, 'moment_fraction_bits': 96}, 'fixture': None if not fixture else {'path': str(fixture), 'sha256': hashlib.sha256(Path(fixture).read_bytes()).hexdigest(), 'use': 'Initial full actor/critic weights and first output-error/input boundaries; later stimuli diagnostic'}, 'hashes': {str(p.relative_to(ROOT) if p.is_relative_to(ROOT) else p): hashlib.sha256(p.read_bytes()).hexdigest() for p in snapshots}, 'limitations': ['Output-loss errors are supplied; no Gaussian sampling, tanh, likelihood, TD scaler or complete AVG loss graph.', 'Backward-only critic calls preserve all adaptive state; critic action-input error export is not implemented.', 'Phased settling preserves the fixed-prediction target; global full-graph tick equivalence is not claimed.', 'No full-width RTL, embodied learning, synthesis/physical signoff or efficiency claim.']}
    (output / 'audit.json').write_text(json.dumps(report, indent=2) + '\n')
    return report

def avg_head_bridge_main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=ROOT / 'runs/avg_network_heads')
    p.add_argument('--hidden', type=int, default=3)
    p.add_argument('--steps', type=int, default=12)
    p.add_argument('--obs', type=int, default=17)
    p.add_argument('--action', type=int, default=6)
    p.add_argument('--seed', type=int, default=7)
    p.add_argument('--python-only', action='store_true')
    p.add_argument('--fixture', type=Path)
    args = p.parse_args()
    if min(args.hidden, args.steps, args.obs, args.action) < 1:
        p.error('All dimensions and steps must be positive')
    report = avg_head_bridge_run(args.output, hidden=args.hidden, obs=args.obs, action=args.action, steps=args.steps, seed=args.seed, verilate=not args.python_only, fixture=args.fixture)
    print(json.dumps({k: report[k] for k in ('passed', 'tiles', 'parameters', 'saturations', 'elapsed_seconds', 'rtl')}, indent=2))
    return 0 if report['passed'] else 1

avg_action_bridge_ACTION_SOURCES = [*avg_head_bridge_HEAD_SOURCES, ROOT / 'runs/avg_rtl_sources/avg_action_path.sv', ROOT / 'runs/avg_rtl_sources/avg_actor_critic_action.sv']

avg_action_bridge_MATH_ATOL = 1e-07

class avg_action_bridge_ActionMath:

    def __init__(self, q):
        self.q = q
        self.ln2 = 195103586505167 >> 48 - q.frac

    def exp(self, x):
        q = self.q
        if not -32 * q.one <= x <= q.one:
            raise ValueError('exp outside supported [-32,1] domain')
        k = x // self.ln2
        r = x - k * self.ln2
        factorial = math.factorial(12)
        p = (q.one + factorial // 2) // factorial
        for n in range(11, -1, -1):
            factorial //= n + 1
            p = q.add(q.mul(p, r), (q.one + factorial // 2) // factorial)
        if k >= 0:
            return q.sat(p << k)
        shift = -k
        return 0 if shift >= 64 else p + (1 << shift - 1) >> shift

    def tanh(self, z):
        q = self.q
        if abs(z) >= 16 * q.one:
            return -q.one if z < 0 else q.one
        e = self.exp(-2 * abs(z))
        t = q.div(q.one - e, q.one + e)
        return -t if z < 0 else t

    def log(self, value):
        q = self.q
        if value <= 0:
            raise ValueError('log domain')
        m = value
        k = 0
        while m >= 2 * q.one:
            m >>= 1
            k += 1
        while m < q.one:
            m <<= 1
            k -= 1
        t = q.div(m - q.one, m + q.one)
        t2 = q.mul(t, t)
        p = t
        total = t
        for n in range(3, 26, 2):
            p = q.mul(p, t2)
            total = q.add(total, p // n)
        return q.add(2 * total, k * self.ln2)

class avg_action_bridge_SampleModel:

    def __init__(self, q):
        self.q = q
        self.math = avg_action_bridge_ActionMath(q)
        self.valid = False

    def forward(self, heads, noise):
        q = self.q
        n = len(noise)
        if len(heads) != 2 * n:
            raise ValueError('Head/noise width mismatch')
        self.noise = list(noise)
        self.scale = []
        self.offset = []
        self.z = []
        self.action = []
        for i in range(n):
            lv = heads[n + i]
            if not -20 * q.one <= lv <= 2 * q.one:
                raise ValueError('Expected clamped log variance')
            half = -(abs(lv) // 2) if lv < 0 else lv // 2
            s = self.math.exp(half)
            offset = q.mul(s, noise[i])
            z = q.add(heads[i], offset)
            self.scale.append(s)
            self.offset.append(offset)
            self.z.append(z)
            self.action.append(self.math.tanh(z))
        self.valid = True
        terms = []
        ln2pi = 517316404464619 >> 48 - q.frac
        for i in range(n):
            mag = abs(self.z[i])
            e = 0 if mag >= 16 * q.one else self.math.exp(-2 * mag)
            correction = 2 * q.add(self.math.ln2 - mag, -self.math.log(q.one + e))
            base = -q.mul(q.one // 2, q.add(q.add(q.mul(noise[i], noise[i]), heads[n + i]), ln2pi))
            terms.append(q.add(base, -correction))
        self.log_prob = q.sat(sum(terms))

    def backward(self, error, alpha=0):
        if not self.valid:
            raise ValueError('Sampling backward without fresh forward')
        q = self.q
        self.gz = [q.add(q.mul(e, q.one - q.mul(a, a)), q.mul(2 * alpha, a)) for (e, a) in zip(error, self.action)]
        self.head_error = [*self.gz, *[q.add(q.mul(g, q.mul(q.one // 2, v)), -q.mul(q.one // 2, alpha)) for (g, v) in zip(self.gz, self.offset)]]
        self.valid = False

def avg_action_bridge_input_errors(network):
    f = network.features
    q = network.q
    return [q.rounded(sum((f.w[0][n][i] * f.ez[0][n] for n in range(f.h)))) for i in range(f.inputs)]

class avg_action_bridge_ConnectedModel:

    def __init__(self, actor, critic, q, obs, actions):
        self.q = q
        self.obs = obs
        self.actions = actions
        self.actor = avg_head_bridge_NetworkModel(actor, 'actor', q)
        self.critic = avg_head_bridge_NetworkModel(critic, 'critic', q)
        self.sample = avg_action_bridge_SampleModel(q)
        self.valid = False
        self.propagated = False

    def forward(self, observation, noise):
        self.actor.forward(observation)
        self.sample.forward(self.actor.output, [self.q.encode(v) for v in noise])
        self.critic.forward([*self.actor.features.pre[0], *self.sample.action], encoded=True)
        self.valid = True
        self.propagated = False

    def propagate(self):
        if not self.valid or self.propagated:
            raise ValueError('No fresh action context')
        self.critic.propagate_fixed([-self.q.one])
        self.critic_input_error = avg_action_bridge_input_errors(self.critic)
        self.action_error = self.critic_input_error[self.obs:]
        self.sample.backward(self.action_error)
        self.actor.propagate_fixed(self.sample.head_error)
        self.propagated = True

    def learn(self):
        if not self.valid or not self.propagated:
            raise ValueError('No actor errors')
        self.actor.learn()
        self.valid = False
        self.propagated = False

def avg_action_bridge_float_action_graph(actor, critic, x, noise):
    (heads, atrace) = avg_head_bridge_float_graph(actor, 'actor', x)
    n = len(noise)
    scale = heads[n:].exp().sqrt()
    z = heads[:n] + scale * noise
    action = z.tanh()
    critic_input = torch.cat((x, action))
    (value, ctrace) = avg_head_bridge_float_graph(critic, 'critic', critic_input)
    return (-value.sum(), {'heads': heads, 'scale': scale, 'z': z, 'action': action, 'critic_input': critic_input, 'value': value, **{f'actor_{k}': v for (k, v) in atrace.items()}, **{f'critic_{k}': v for (k, v) in ctrace.items()}})

class avg_action_bridge_ActionBench(avg_head_bridge_HeadBench):

    def __init__(self, hidden, obs, actions, q):
        super().__init__(hidden, obs, actions, q)
        start = next((i for (i, line) in enumerate(self.lines) if line.startswith('logic actor_cfg')))
        self.lines = self.lines[:start]
        for role in ('actor', 'critic'):
            self.lines += [f'logic {role}_cfg=0;', f'integer {role}_layer=0,{role}_neuron=0,{role}_index=0;', f'q_t {role}_cfgvalue=0;']
        self.lines += ['logic bridge_fwd=0,bridge_tick=0,bridge_learn=0,bridge_done,bridge_busy;', f'q_t observation[{obs}],noise[{actions}],action_value[{actions}],action_error[{actions}],critic_value;', 'q_t exp_input=0,tanh_input=0;', f'avg_actor_critic_action #(.OBS({obs}),.ACTIONS({actions}),.HIDDEN({hidden})) dut(', '.clk,.rst_n,.cfg_we(actor_cfg||critic_cfg),.cfg_role(critic_cfg),', '.cfg_layer(critic_cfg?critic_layer:actor_layer),.cfg_neuron(critic_cfg?critic_neuron:actor_neuron),', '.cfg_index(critic_cfg?critic_index:actor_index),.cfg_value(critic_cfg?critic_cfgvalue:actor_cfgvalue),', '.forward_i(bridge_fwd),.propagate_i(bridge_tick),.learn_i(bridge_learn),', '.observation_i(observation),.noise_i(noise),', f'.slope_i({avg_tile_bridge_literal(q.encode(0.01))}),.floor_i({avg_tile_bridge_literal(q.encode(1e-08))}),', f'.beta2_i({avg_tile_bridge_literal(q.encode(0.999))}),.epsilon_i({avg_tile_bridge_literal(q.encode(1e-08))}),', f'.actor_lr_i({avg_tile_bridge_literal(q.encode(1.1e-05))}),.critic_lr_i({avg_tile_bridge_literal(q.encode(7.7e-05))}),', '.busy_o(bridge_busy),.done_o(bridge_done),.action_o(action_value),.value_o(critic_value),.action_error_o(action_error));', 'initial begin repeat(3)@(negedge clk);rst_n=1;']

    def check(self, path, value):
        if path.startswith(('actor.', 'critic.')):
            path = 'dut.' + path
        super().check(path, value)

    def math_checks(self, q):
        math_model = avg_action_bridge_ActionMath(q)
        for val in np.linspace(-32.0, 1.0, 97):
            raw = q.encode(val)
            self.start_group('check_exp')
            self.lines.append(f'exp_input={avg_tile_bridge_literal(raw)};#1;')
            self.check('avg_action_math::expq(exp_input)', math_model.exp(raw))
            self.end_group()
        for val in np.linspace(-20.0, 20.0, 161):
            raw = q.encode(val)
            self.start_group('check_tanh')
            self.lines.append(f'tanh_input={avg_tile_bridge_literal(raw)};#1;')
            self.check('avg_action_math::tanhq(tanh_input)', math_model.tanh(raw))
            self.end_group()

    def connected_forward(self, model):
        self.start_group('check_connected_forward')
        for (i, v) in enumerate(model.actor.features.pre[0]):
            self.lines.append(f'observation[{i}]={avg_tile_bridge_literal(v)};')
        for (i, v) in enumerate(model.sample.noise):
            self.lines.append(f'noise[{i}]={avg_tile_bridge_literal(v)};')
        self.pulse('bridge', 'fwd')
        for role in ('actor', 'critic'):
            network = getattr(model, role)
            f = network.features
            for l in range(2):
                for i in range(f.h):
                    self.check(f'{role}.features.z{l}[{i}]', f.z[l][i])
                    self.check(f'{role}.features.h{l}[{i}]', f.hv[l][i])
            for (i, v) in enumerate(f.y):
                self.check(f'{role}.normalized[{i}]', v)
            for (i, v) in enumerate(network.raw):
                self.check(f'{role}.raw[{i}]', v)
        for bank in ('scale', 'z'):
            for (i, v) in enumerate(getattr(model.sample, bank)):
                self.check(f'dut.sample.{bank}[{i}]', v)
        for (i, v) in enumerate(model.sample.action):
            self.check(f'action_value[{i}]', v)
        self.check('critic_value', model.critic.output[0])
        self.end_group()

    def connected_propagated(self, model):
        self.start_group('check_connected_propagated')
        self.pulse('bridge', 'tick')
        for (i, v) in enumerate(model.critic_input_error):
            self.check(f'dut.critic_error[{i}]', v)
        for (i, v) in enumerate(model.action_error):
            self.check(f'action_error[{i}]', v)
        for (i, v) in enumerate(model.sample.gz):
            self.check(f'dut.sample.pre_tanh_error[{i}]', v)
        for (i, v) in enumerate(model.sample.head_error):
            self.check(f'dut.head_errors[{i}]', v)
        for role in ('actor', 'critic'):
            n = getattr(model, role)
            f = n.features
            for (i, v) in enumerate(n.head_errors):
                self.check(f'{role}.head_ez[{i}]', v)
            for (i, v) in enumerate(f.boundary):
                self.check(f'{role}.feature_boundary[{i}]', v)
            for l in range(2):
                for i in range(f.h):
                    self.check(f'{role}.features.eh{l}[{i}]', f.eh[l][i])
                    self.check(f'{role}.features.ez{l}[{i}]', f.ez[l][i])
        self.end_group()

    def learned(self, model):
        self.pulse('bridge', 'learn')
        self.state('actor', model.actor, False)
        self.state('critic', model.critic, False)

    def write(self, path):
        super().write(path)
        path.write_text(path.read_text().replace('PASS AVG network heads', 'PASS AVG actor action critic return'))

def avg_action_bridge_run(output, *, hidden=3, obs=17, actions=6, steps=12, seed=7, verilate=True, fixture=None):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'audit.json').exists() or (output / 'build.log').exists():
        raise FileExistsError('Choose a fresh evidence directory')
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    captured = torch.load(fixture, map_location='cpu', weights_only=True) if fixture else None
    if captured:
        hidden = captured['config']['hidden_units']
        obs = captured['config']['obs_dim']
        actions = captured['config']['action_dim']
    agent = AVG(AVGConfig(obs_dim=obs, action_dim=actions, hidden_units=hidden)) if not captured else None
    initial = {role: captured['before'][role] if captured else getattr(agent, role).state_dict() for role in ('actor', 'critic')}
    actor = {k: torch.nn.Parameter(v.detach().double().clone()) for (k, v) in initial['actor'].items()}
    critic = {k: torch.nn.Parameter(v.detach().double().clone(), requires_grad=False) for (k, v) in initial['critic'].items()}
    optimizer = torch.optim.Adam(actor.values(), lr=1.1e-05, betas=(0.0, 0.999))
    q = avg_tile_bridge_Fixed()
    model = avg_action_bridge_ConnectedModel(actor, critic, q, obs, actions)
    frozen = copy.deepcopy((model.critic.w, model.critic.m, model.critic.v, model.critic.g, model.critic.bp, model.critic.features.w, model.critic.features.m, model.critic.features.v, model.critic.features.g, model.critic.features.bp))
    bench = avg_action_bridge_ActionBench(hidden, obs, actions, q) if verilate else None
    if bench:
        bench.configure('actor', model.actor)
        bench.configure('critic', model.critic)
        bench.math_checks(q)
    math_model = avg_action_bridge_ActionMath(q)
    math_errors = {'exp_max_abs': max((abs(q.decode(math_model.exp(q.encode(x))) - math.exp(x)) for x in np.linspace(-32, 1, 4097))), 'tanh_max_abs': max((abs(q.decode(math_model.tanh(q.encode(x))) - math.tanh(x)) for x in np.linspace(-20, 20, 4097)))}
    snapshots = []
    for source in [Path(__file__), ROOT / 'scripts/main_flow.py', ROOT / 'scripts/main_flow.py', ROOT / 'scripts/avg_replication.py', *avg_action_bridge_ACTION_SOURCES]:
        dest = output / ('rtl' if source.suffix == '.sv' else 'sources') / source.name
        dest.parent.mkdir(exist_ok=True)
        shutil.copyfile(source, dest)
        snapshots.append(dest)
    history = []
    start = time.monotonic()
    for step in range(1, steps + 1):
        x = rng.normal(0, 0.5, obs)
        noise = rng.normal(0, 1, actions)
        if captured and step == 1:
            x = captured['transition']['observation'].double().numpy().reshape(-1)
            recorded_noise = captured['result']['actor_trace']['standard_normal']
            if isinstance(recorded_noise, dict):
                recorded_noise = recorded_noise['value']
            noise = recorded_noise.double().numpy().reshape(-1)
        model.forward(x, noise)
        if bench:
            bench.connected_forward(model)
        (loss, trace) = avg_action_bridge_float_action_graph(actor, critic, torch.tensor(x, dtype=torch.float64), torch.tensor(noise, dtype=torch.float64))
        extra = ('action', 'critic_input', 'heads', 'z')
        gradients = torch.autograd.grad(loss, [*actor.values(), *[trace[k] for k in extra]])
        expected = dict(zip(actor, gradients[:len(actor)]))
        errors = dict(zip(extra, gradients[len(actor):]))
        action_error = avg_tile_bridge_comparison([q.decode(v) for v in model.sample.action], trace['action'].detach())
        value_error = avg_tile_bridge_comparison([q.decode(model.critic.output[0])], trace['value'].detach())
        model.propagate()
        if bench:
            bench.connected_propagated(model)
        return_error = avg_tile_bridge_comparison([q.decode(v) for v in model.critic_input_error], errors['critic_input'])
        head_error = avg_tile_bridge_comparison([q.decode(v) for v in model.sample.head_error], errors['heads'])
        model.learn()
        if bench:
            bench.learned(model)
        grad_checks = [avg_tile_bridge_comparison(v, expected[k]) for (k, v) in model.actor.tensors('g').items()]
        optimizer.zero_grad()
        for (k, p) in actor.items():
            p.grad = expected[k].detach().clone()
        optimizer.step()
        weight_error = max((avg_tile_bridge_comparison(v, actor[k].detach())['max_abs'] for (k, v) in model.actor.tensors().items()))
        moment_error = max((avg_tile_bridge_comparison(v, optimizer.state[actor[k]][name])['max_abs'] for (bank, name) in [('m', 'exp_avg'), ('v', 'exp_avg_sq')] for (k, v) in model.actor.tensors(bank).items()))
        critic_frozen = frozen == (model.critic.w, model.critic.m, model.critic.v, model.critic.g, model.critic.bp, model.critic.features.w, model.critic.features.m, model.critic.features.v, model.critic.features.g, model.critic.features.bp)
        passed = max(action_error['max_abs'], value_error['max_abs'], return_error['max_abs'], head_error['max_abs']) <= avg_action_bridge_MATH_ATOL and weight_error <= avg_tile_bridge_TOLERANCES['weight_atol'] and (moment_error <= avg_tile_bridge_TOLERANCES['moment_atol']) and critic_frozen and all((g['max_abs'] <= avg_tile_bridge_TOLERANCES['gradient_atol'] and (g['relative_l2'] is None or g['relative_l2'] <= avg_tile_bridge_TOLERANCES['gradient_relative_l2']) for g in grad_checks))
        history.append({'step': step, 'passed': passed, 'action_max_abs': action_error['max_abs'], 'value_max_abs': value_error['max_abs'], 'critic_input_error_max_abs': return_error['max_abs'], 'head_error_max_abs': head_error['max_abs'], 'gradient_max_abs': max((g['max_abs'] for g in grad_checks)), 'gradient_max_relative_l2': max((g['relative_l2'] or 0 for g in grad_checks)), 'weight_max_abs': weight_error, 'moment_max_abs': moment_error, 'critic_adaptive_state_exact': critic_frozen})
    owners = []
    for (role, ni, outputs) in [('actor', obs, 2 * actions), ('critic', obs + actions, 1)]:
        for (layer, fan, count) in [(0, ni, hidden), (1, hidden, hidden), (2, hidden, outputs)]:
            for i in range(count):
                owners.append({'role': role, 'layer': layer, 'neuron': i, 'fanin': fan, 'parameters': fan + 1, 'instance': f'tb.dut.{role}.features.neurons[{i}].layer{layer}' if layer < 2 else f'tb.dut.{role}.heads[{i}].neuron'})
    (output / 'ownership.json').write_text(json.dumps(owners, indent=2) + '\n')
    snapshots.append(output / 'ownership.json')
    rtl = {'status': 'not_run'}
    if bench:
        tb = output / 'tb.sv'
        bench.write(tb)
        snapshots += [tb, output / 'expected.mem']
        command = ['verilator', '--binary', '--timing', '--assert', '--top-module', 'tb', '-j', '4', '--output-groups', '0', '-CFLAGS', '-O0', '--Mdir', str(output / 'obj'), *[str(output / 'rtl' / p.name) for p in avg_action_bridge_ACTION_SOURCES], str(tb)]
        env = {**os.environ, 'LC_ALL': 'C', 'LANG': 'C'}
        with (output / 'build.log').open('w') as log:
            built = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env)
        rtl = {'status': 'build_failed', 'command': command, 'returncode': built.returncode}
        if not built.returncode:
            sim = subprocess.run([str(output / 'obj/Vtb')], capture_output=True, text=True, env=env)
            (output / 'simulation.log').write_text(sim.stdout + sim.stderr)
            rtl = {'status': 'passed' if not sim.returncode and 'PASS AVG actor action critic return' in sim.stdout else 'simulation_failed', 'command': command, 'returncode': sim.returncode, 'output': sim.stdout}
    report = {'schema': 'avg-action-critic-return-v1', 'scope': 'Actor -Q objective component through sampled tanh action and frozen critic; NOT complete AVG', 'passed': all((h['passed'] for h in history)) and max(math_errors.values()) <= avg_action_bridge_MATH_ATOL and (not q.saturations) and (not bench or rtl['status'] == 'passed'), 'hidden': hidden, 'obs': obs, 'actions': actions, 'steps': steps, 'seed': seed, 'tiles': len(owners), 'parameters': sum((o['parameters'] for o in owners)), 'math': math_errors, 'math_atol': avg_action_bridge_MATH_ATOL, 'gradient_tolerances': avg_tile_bridge_TOLERANCES, 'saturations': q.saturations, 'history': history, 'rtl': rtl, 'elapsed_seconds': time.monotonic() - start, 'fixture': None if not fixture else {'path': str(fixture), 'sha256': hashlib.sha256(Path(fixture).read_bytes()).hexdigest(), 'use': 'Initial actor/critic weights; first observation and recorded Gaussian standard noise only'}, 'hashes': {str(p.relative_to(ROOT) if p.is_relative_to(ROOT) else p): hashlib.sha256(p.read_bytes()).hexdigest() for p in snapshots}, 'limitations': ['Noise is supplied, not generated on chip. No entropy/log probability, TD loss/scaler or critic update.', 'Exp/tanh are explicit fixed-point approximations; analytic VJPs approximate the float target.', 'No embodied rollout, full-width RTL, synthesis, physical signoff or speed/energy claim.']}
    (output / 'audit.json').write_text(json.dumps(report, indent=2) + '\n')
    return report

def avg_action_bridge_main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=ROOT / 'runs/avg_action_critic_return')
    p.add_argument('--hidden', type=int, default=3)
    p.add_argument('--obs', type=int, default=17)
    p.add_argument('--actions', type=int, default=6)
    p.add_argument('--steps', type=int, default=12)
    p.add_argument('--seed', type=int, default=7)
    p.add_argument('--python-only', action='store_true')
    p.add_argument('--fixture', type=Path)
    a = p.parse_args()
    if min(a.hidden, a.obs, a.actions, a.steps) < 1:
        p.error('Dimensions and steps must be positive')
    report = avg_action_bridge_run(a.output, hidden=a.hidden, obs=a.obs, actions=a.actions, steps=a.steps, seed=a.seed, verilate=not a.python_only, fixture=a.fixture)
    print(json.dumps({k: report[k] for k in ('passed', 'tiles', 'parameters', 'saturations', 'math', 'elapsed_seconds', 'rtl')}, indent=2))
    return 0 if report['passed'] else 1

avg_transition_bridge_SOURCES = [*avg_action_bridge_ACTION_SOURCES, ROOT / 'runs/avg_rtl_sources/avg_td_scaler.sv', ROOT / 'runs/avg_rtl_sources/avg_transition.sv']

avg_transition_bridge_RTOL = 1e-05

avg_transition_bridge_ATOL = 1e-06

def avg_transition_bridge_truncdiv(a, b):
    if b == 0:
        raise ZeroDivisionError('wide fixed divide')
    return (-1 if (a < 0) != (b < 0) else 1) * (abs(a) // abs(b))

def avg_transition_bridge_wide(n):
    if not -(1 << 127) <= n < 1 << 127:
        raise OverflowError('128-bit scalar overflow')
    return n

def avg_transition_bridge_sample32(a):
    mag = abs(a)
    shift = mag.bit_length() - 24
    if shift <= 0:
        return a
    base = mag >> shift
    rem = mag - (base << shift)
    half = 1 << shift - 1
    if rem > half or (rem == half and base & 1):
        base += 1
    result = base << shift
    return -result if a < 0 else result

class avg_transition_bridge_Scaler:

    def __init__(self, q):
        self.q = q
        self.count = [0] * 3
        self.mean = [0] * 3
        self.m2 = [0] * 3
        self.episode_return = 0
        self.sigma = q.one

    def mul(self, a, b):
        n = abs(a * b) + (1 << self.q.frac - 1) >> self.q.frac
        return avg_transition_bridge_wide(-n if a * b < 0 else n)

    def update(self, reward, log_prob, alpha, gamma, terminated):
        q = self.q
        er = q.add(reward, -q.mul(alpha, log_prob))
        total = avg_transition_bridge_wide(self.episode_return + er)
        samples = [avg_transition_bridge_sample32(er), avg_transition_bridge_sample32(0 if terminated else gamma), avg_transition_bridge_sample32(self.mul(total, total))]
        for i in range(3 if terminated else 2):
            if self.count[i] == (1 << 32) - 1:
                raise OverflowError('statistics counter overflow')
            self.count[i] += 1
            delta = avg_transition_bridge_wide(samples[i] - self.mean[i])
            self.mean[i] = avg_transition_bridge_wide(self.mean[i] + avg_transition_bridge_truncdiv(delta, self.count[i]))
            self.m2[i] = avg_transition_bridge_wide(self.m2[i] + self.mul(delta, samples[i] - self.mean[i]))
        variance = avg_transition_bridge_wide(avg_transition_bridge_truncdiv(self.m2[0], self.count[0]) + self.mul(avg_transition_bridge_truncdiv(self.m2[1], self.count[1]), self.mean[2]))
        variance = max(variance, (q.one + 5000) // 10000)
        if variance <= (q.one + 50) // 100 and self.count[2] == 0:
            self.sigma = q.one
        else:
            self.sigma = q.root(variance << q.frac)
        self.episode_return = 0 if terminated else total

class avg_transition_bridge_Learner:

    def __init__(self, actor, critic, q):
        self.q = q
        self.actor = avg_head_bridge_NetworkModel(actor, 'actor', q)
        self.critic = avg_head_bridge_NetworkModel(critic, 'critic', q)
        self.sample = avg_action_bridge_SampleModel(q)
        self.scaler = avg_transition_bridge_Scaler(q)
        self.alpha = q.encode(0.3)
        self.gamma = q.encode(0.99)
        self.pending = False
        self.updates = 0

    def act(self, obs, noise):
        if self.pending:
            raise ValueError('Unconsumed action')
        self.actor.forward(obs)
        self.obs = list(self.actor.features.pre[0])
        self.noise = [self.q.encode(v) for v in noise]
        self.sample.forward(self.actor.output, self.noise)
        self.action = list(self.sample.action)
        self.log_prob = self.sample.log_prob
        self.pending = True
        return (self.action, self.log_prob)

    def update(self, next_obs, next_noise, reward, terminated):
        if not self.pending:
            raise ValueError('Update without action')
        q = self.q
        r = q.encode(reward)
        self.scaler.update(r, self.log_prob, self.alpha, self.gamma, terminated)
        self.actor.forward(next_obs)
        self.sample.forward(self.actor.output, [q.encode(v) for v in next_noise])
        self.next_log_prob = self.sample.log_prob
        self.critic.forward([*self.actor.features.pre[0], *self.sample.action], encoded=True)
        self.next_q = self.critic.output[0]
        self.target = q.add(r, 0 if terminated else q.mul(self.gamma, q.add(self.next_q, -q.mul(self.alpha, self.next_log_prob))))
        self.actor.forward(self.obs, encoded=True)
        self.sample.forward(self.actor.output, self.noise)
        if self.sample.action != self.action or self.sample.log_prob != self.log_prob:
            raise AssertionError('Recomputed action changed')
        self.critic.forward([*self.obs, *self.action], encoded=True)
        self.current_q = self.critic.output[0]
        self.td_error = q.add(self.target, -self.current_q)
        self.policy_loss = q.add(q.mul(self.alpha, self.log_prob), -self.current_q)
        self.critic_loss = self.scaler.mul(q.div(self.td_error, self.scaler.sigma), q.div(self.td_error, self.scaler.sigma))
        self.critic_seed = q.sat(-2 * q.div(q.div(self.td_error, self.scaler.sigma), self.scaler.sigma))
        self.critic.propagate_fixed([-q.one])
        self.action_error = avg_action_bridge_input_errors(self.critic)[len(self.obs):]
        self.sample.backward(self.action_error, self.alpha)
        self.actor.propagate_fixed(self.sample.head_error)
        self.actor.learn()
        self.critic.forward([*self.obs, *self.action], encoded=True)
        if self.critic.output[0] != self.current_q:
            raise AssertionError('Critic changed during actor update')
        self.critic.propagate_fixed([self.critic_seed])
        self.critic.learn()
        self.pending = False
        self.updates += 1

def avg_transition_bridge_float_sample(params, x, noise):
    (heads, trace) = avg_head_bridge_float_graph(params, 'actor', x)
    n = len(noise)
    scale = heads[n:].exp().sqrt()
    z = heads[:n] + scale * noise
    action = z.tanh()
    log_prob = -0.5 * (noise.square() + heads[n:] + math.log(2 * math.pi)).sum()
    log_prob -= (2 * (math.log(2) - z - F.softplus(-2 * z))).sum()
    return (action, log_prob)

class avg_transition_bridge_Reference:

    def __init__(self, actor, critic):
        self.actor = {k: torch.nn.Parameter(v.detach().double().clone()) for (k, v) in actor.items()}
        self.critic = {k: torch.nn.Parameter(v.detach().double().clone()) for (k, v) in critic.items()}
        self.aopt = torch.optim.Adam(self.actor.values(), lr=1.1e-05, betas=(0.0, 0.999))
        self.copt = torch.optim.Adam(self.critic.values(), lr=7.7e-05, betas=(0.0, 0.999))
        self.scaler = TDErrorScaler()
        self.episode_return = 0.0
        self.pending = False

    def act(self, obs, noise):
        self.obs = torch.tensor(obs, dtype=torch.float64)
        (self.action, self.log_prob) = avg_transition_bridge_float_sample(self.actor, self.obs, torch.tensor(noise, dtype=torch.float64))
        return (self.action.detach(), float(self.log_prob.detach()))

    def update(self, nobs, nnoise, reward, terminated):
        er = reward - 0.3 * float(self.log_prob.detach())
        self.episode_return += er
        self.scaler.update(er, 0.0 if terminated else 0.99, self.episode_return if terminated else None)
        if terminated:
            self.episode_return = 0.0
        (current_q, _) = avg_head_bridge_float_graph(self.critic, 'critic', torch.cat((self.obs, self.action.detach())))
        with torch.no_grad():
            (na, nlp) = avg_transition_bridge_float_sample(self.actor, torch.tensor(nobs, dtype=torch.float64), torch.tensor(nnoise, dtype=torch.float64))
            (nq, _) = avg_head_bridge_float_graph(self.critic, 'critic', torch.cat((torch.tensor(nobs, dtype=torch.float64), na)))
            self.next_q = float(nq[0])
            self.next_log_prob = float(nlp)
            self.target = reward + (0.0 if terminated else 0.99) * (self.next_q - 0.3 * self.next_log_prob)
        self.current_q = float(current_q[0].detach())
        self.td_error = self.target - self.current_q
        self.critic_seed = -2 * self.td_error / self.scaler.sigma ** 2
        critic_loss = ((self.target - current_q) / self.scaler.sigma).square().sum()
        (policy_q, _) = avg_head_bridge_float_graph(self.critic, 'critic', torch.cat((self.obs, self.action)))
        policy_loss = 0.3 * self.log_prob - policy_q.sum()
        self.policy_loss = float(policy_loss.detach())
        self.critic_loss = float(critic_loss.detach())
        self.agrads = dict(zip(self.actor, torch.autograd.grad(policy_loss, tuple(self.actor.values()))))
        self.aopt.zero_grad()
        for (k, p) in self.actor.items():
            p.grad = self.agrads[k].clone()
        self.aopt.step()
        self.cgrads = dict(zip(self.critic, torch.autograd.grad(critic_loss, tuple(self.critic.values()))))
        self.copt.zero_grad()
        for (k, p) in self.critic.items():
            p.grad = self.cgrads[k].clone()
        self.copt.step()

def avg_transition_bridge_compare(a, b):
    a = torch.as_tensor(a, dtype=torch.float64)
    b = torch.as_tensor(b, dtype=torch.float64).detach()
    difference = (a - b).abs()
    allowed = avg_transition_bridge_ATOL + avg_transition_bridge_RTOL * b.abs()
    return {'passed': bool(torch.isfinite(a).all() and torch.isfinite(b).all() and (difference <= allowed).all()), 'max_abs': float(difference.max()), 'max_tolerance_ratio': float((difference / allowed).max())}

class avg_transition_bridge_TransitionBench(avg_action_bridge_ActionBench):

    def __init__(self, h, obs, actions, q):
        super().__init__(h, obs, actions, q)
        start = next((i for (i, line) in enumerate(self.lines) if line.startswith('logic actor_cfg')))
        self.lines = self.lines[:start]
        for role in ('actor', 'critic'):
            self.lines += [f'logic {role}_cfg=0;', f'integer {role}_layer=0,{role}_neuron=0,{role}_index=0;', f'q_t {role}_cfgvalue=0;']
        self.lines += ['logic bridge_act=0,bridge_update=0,bridge_busy,bridge_done,terminated=0;', f'q_t observation[{obs}],noise[{actions}],nobs[{obs}],nnoise[{actions}],action_value[{actions}],lp,td,sigma,policy_loss,reward=0;wide_t critic_loss;', f'avg_transition #(.OBS({obs}),.ACTIONS({actions}),.HIDDEN({h})) dut(', '.clk,.rst_n,.cfg_we(actor_cfg||critic_cfg),.cfg_role(critic_cfg),', '.cfg_layer(critic_cfg?critic_layer:actor_layer),.cfg_neuron(critic_cfg?critic_neuron:actor_neuron),', '.cfg_index(critic_cfg?critic_index:actor_index),.cfg_value(critic_cfg?critic_cfgvalue:actor_cfgvalue),', '.act_i(bridge_act),.update_i(bridge_update),.terminated_i(terminated),', '.observation_i(observation),.noise_i(noise),.next_observation_i(nobs),.next_noise_i(nnoise),.reward_i(reward),', f'.alpha_i({avg_tile_bridge_literal(q.encode(0.3))}),.gamma_i({avg_tile_bridge_literal(q.encode(0.99))}),', f'.slope_i({avg_tile_bridge_literal(q.encode(0.01))}),.floor_i({avg_tile_bridge_literal(q.encode(1e-08))}),', f'.beta2_i({avg_tile_bridge_literal(q.encode(0.999))}),.epsilon_i({avg_tile_bridge_literal(q.encode(1e-08))}),', f'.actor_lr_i({avg_tile_bridge_literal(q.encode(1.1e-05))}),.critic_lr_i({avg_tile_bridge_literal(q.encode(7.7e-05))}),', '.busy_o(bridge_busy),.done_o(bridge_done),.action_o(action_value),.log_prob_o(lp),.td_error_o(td),.sigma_o(sigma),.policy_loss_o(policy_loss),.critic_loss_o(critic_loss));', 'initial begin repeat(3)@(negedge clk);rst_n=1;']

    def acted(self, model):
        for (i, v) in enumerate(model.obs):
            self.lines.append(f'observation[{i}]={avg_tile_bridge_literal(v)};')
        for (i, v) in enumerate(model.noise):
            self.lines.append(f'noise[{i}]={avg_tile_bridge_literal(v)};')
        self.pulse('bridge', 'act')
        self.start_group('check_action')
        for (i, v) in enumerate(model.action):
            self.check(f'action_value[{i}]', v)
        self.check('lp', model.log_prob)
        self.end_group()

    def updated(self, model, nobs, nnoise, reward, term):
        q = model.q
        for (i, v) in enumerate(nobs):
            self.lines.append(f'nobs[{i}]={avg_tile_bridge_literal(q.encode(v))};')
        for (i, v) in enumerate(nnoise):
            self.lines.append(f'nnoise[{i}]={avg_tile_bridge_literal(q.encode(v))};')
        self.lines.append(f'reward={avg_tile_bridge_literal(q.encode(reward))};terminated={int(term)};')
        self.pulse('bridge', 'update')
        self.start_group('check_transition')
        for (path, value) in [('sigma', model.scaler.sigma), ('td', model.td_error), ('dut.target', model.target), ('dut.current_q', model.current_q), ('dut.next_q', model.next_q), ('dut.next_lp', model.next_log_prob), ('dut.critic_td_seed', model.critic_seed)]:
            self.check(path, value)
        self.check('dut.scaler.episode_return', model.scaler.episode_return)
        self.check('policy_loss', model.policy_loss)
        self.check('critic_loss', model.critic_loss)
        for i in range(3):
            self.check(f'dut.scaler.count[{i}]', model.scaler.count[i])
            self.check(f'dut.scaler.mean[{i}]', model.scaler.mean[i])
            self.check(f'dut.scaler.m2[{i}]', model.scaler.m2[i])
        for (i, v) in enumerate(model.sample.head_error):
            self.check(f'dut.head_errors[{i}]', v)
        self.end_group()
        self.state('actor', model.actor, False)
        self.state('critic', model.critic, False)

    def write(self, path):
        super().write(path)
        path.write_text(path.read_text().replace('PASS AVG actor action critic return', 'PASS complete AVG transition'))

def avg_transition_bridge_run(output, *, h=3, obs=17, actions=6, steps=100, frac=40, seed=7, verilate=True, fixture=None):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'audit.json').exists() or (output / 'build.log').exists():
        raise FileExistsError('Choose a fresh evidence directory')
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    captured = torch.load(fixture, map_location='cpu', weights_only=True) if fixture else None
    if captured:
        h = captured['config']['hidden_units']
        obs = captured['config']['obs_dim']
        actions = captured['config']['action_dim']
    agent = AVG(AVGConfig(obs_dim=obs, action_dim=actions, hidden_units=h)) if not captured else None
    initial = {r: captured['before'][r] if captured else getattr(agent, r).state_dict() for r in ('actor', 'critic')}
    q = avg_tile_bridge_Fixed(frac)
    model = avg_transition_bridge_Learner(initial['actor'], initial['critic'], q)
    ref = avg_transition_bridge_Reference(initial['actor'], initial['critic'])
    bench = avg_transition_bridge_TransitionBench(h, obs, actions, q) if verilate else None
    if bench:
        bench.configure('actor', model.actor)
        bench.configure('critic', model.critic)
    snapshots = []
    for source in [Path(__file__), ROOT / 'scripts/main_flow.py', ROOT / 'scripts/main_flow.py', ROOT / 'scripts/main_flow.py', ROOT / 'scripts/avg_replication.py', *avg_transition_bridge_SOURCES]:
        dest = output / ('rtl' if source.suffix == '.sv' else 'sources') / source.name
        dest.parent.mkdir(exist_ok=True)
        shutil.copyfile(source, dest)
        snapshots.append(dest)
    history = []
    transitions = []
    started = time.monotonic()
    for step in range(1, steps + 1):
        x = rng.normal(0, 0.5, obs)
        noise = rng.normal(0, 1, actions)
        nx = rng.normal(0, 0.5, obs)
        nn = rng.normal(0, 1, actions)
        reward = float(rng.normal(0.5, 0.7))
        term = step % 7 == 0
        truncated = step % 13 == 0 and (not term)
        if captured and step == 1:
            t = captured['transition']
            x = t['observation'].double().numpy().reshape(-1)
            nx = t['next_observation'].double().numpy().reshape(-1)
            noise = captured['result']['actor_trace']['standard_normal'].double().numpy().reshape(-1)
            nn = captured['result']['update_trace']['actor_next']['standard_normal'].double().numpy().reshape(-1)
            reward = float(t['reward'])
            term = bool(t['terminated'])
        model.act(x, noise)
        (ra, rlp) = ref.act(x, noise)
        checks = {'action': avg_transition_bridge_compare([q.decode(v) for v in model.action], ra), 'log_prob': avg_transition_bridge_compare(q.decode(model.log_prob), rlp)}
        if bench:
            bench.acted(model)
        model.update(nx, nn, reward, term)
        ref.update(nx, nn, reward, term)
        if bench:
            bench.updated(model, nx, nn, reward, term)
        for name in ('target', 'current_q', 'next_q', 'next_log_prob', 'td_error', 'critic_seed', 'policy_loss'):
            checks[name] = avg_transition_bridge_compare(q.decode(getattr(model, name)), getattr(ref, name))
        checks['critic_loss'] = avg_transition_bridge_compare(model.critic_loss / q.one, ref.critic_loss)
        checks['sigma'] = avg_transition_bridge_compare(q.decode(model.scaler.sigma), ref.scaler.sigma)
        checks['episode_return'] = avg_transition_bridge_compare(model.scaler.episode_return / q.one, ref.episode_return)
        for (i, name) in enumerate(('reward', 'discount', 'return_squared')):
            st = getattr(ref.scaler, name)
            checks[name + '_mean'] = avg_transition_bridge_compare(model.scaler.mean[i] / q.one, float(st.mean))
            checks[name + '_m2'] = avg_transition_bridge_compare(model.scaler.m2[i] / q.one, float(st.m2))
            if model.scaler.count[i] != st.count:
                raise AssertionError('Scaler count mismatch')
        for (role, params, opt, grads) in [('actor', ref.actor, ref.aopt, ref.agrads), ('critic', ref.critic, ref.copt, ref.cgrads)]:
            candidate = getattr(model, role)
            for (bank, state) in [('w', None), ('g', None), ('m', 'exp_avg'), ('v', 'exp_avg_sq')]:
                for (key, value) in candidate.tensors(bank).items():
                    expected = params[key].detach() if bank == 'w' else grads[key] if bank == 'g' else opt.state[params[key]][state]
                    checks[f'{role}.{bank}.{key}'] = avg_transition_bridge_compare(value, expected)
        history.append({'step': step, 'terminated': term, 'truncated': truncated, 'passed': all((c['passed'] for c in checks.values())), 'checks': checks})
        transitions.append({'observation': x.tolist(), 'noise': noise.tolist(), 'next_observation': nx.tolist(), 'next_noise': nn.tolist(), 'reward': reward, 'terminated': term, 'truncated': truncated})
    (output / 'transitions.json').write_text(json.dumps(transitions) + '\n')
    snapshots.append(output / 'transitions.json')
    rtl = {'status': 'not_run'}
    if bench:
        tb = output / 'tb.sv'
        bench.write(tb)
        snapshots += [tb, output / 'expected.mem']
        command = ['verilator', '--binary', '--timing', '--assert', '--top-module', 'tb', '-j', '4', '--output-groups', '0', f'-DAVG_FRAC={frac}', '-CFLAGS', '-O0', '--Mdir', str(output / 'obj'), *[str(output / 'rtl' / p.name) for p in avg_transition_bridge_SOURCES], str(tb)]
        env = {**os.environ, 'LC_ALL': 'C', 'LANG': 'C'}
        with (output / 'build.log').open('w') as log:
            built = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env)
        rtl = {'status': 'build_failed', 'command': command, 'returncode': built.returncode}
        if not built.returncode:
            sim = subprocess.run([str(output / 'obj/Vtb')], capture_output=True, text=True, env=env)
            (output / 'simulation.log').write_text(sim.stdout + sim.stderr)
            rtl = {'status': 'passed' if not sim.returncode and 'PASS complete AVG transition' in sim.stdout else 'simulation_failed', 'command': command, 'returncode': sim.returncode, 'output': sim.stdout}
    report = {'schema': 'avg-complete-transition-v1', 'scope': 'Complete supplied-noise AVG transition and both local Adam updates; functional fixed point, not physical signoff', 'passed': all((h['passed'] for h in history)) and (not q.saturations) and (not bench or rtl['status'] == 'passed'), 'obs': obs, 'actions': actions, 'hidden': h, 'steps': steps, 'frac': frac, 'seed': seed, 'rtol': avg_transition_bridge_RTOL, 'atol': avg_transition_bridge_ATOL, 'saturations': q.saturations, 'history': history, 'rtl': rtl, 'elapsed_seconds': time.monotonic() - started, 'fixture': None if not fixture else {'path': str(fixture), 'sha256': hashlib.sha256(Path(fixture).read_bytes()).hexdigest()}, 'hashes': {str(p.relative_to(ROOT) if p.is_relative_to(ROOT) else p): hashlib.sha256(p.read_bytes()).hexdigest() for p in snapshots}, 'limitations': ['Noise supplied externally; no embodied/gait claim.', 'Reference uses float64 graph and original float32-sampled Welford statistics; no float32 bitwise parity claim.', 'Global graph tick timing differs; contexts recomputed before local backward passes.', 'No full-width RTL or physical signoff claim from functional audit.']}
    (output / 'audit.json').write_text(json.dumps(report, indent=2) + '\n')
    return report

def avg_transition_bridge_main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=ROOT / 'runs/avg_complete_transition')
    p.add_argument('--hidden', type=int, default=3)
    p.add_argument('--obs', type=int, default=17)
    p.add_argument('--actions', type=int, default=6)
    p.add_argument('--steps', type=int, default=100)
    p.add_argument('--frac', type=int, default=40)
    p.add_argument('--seed', type=int, default=7)
    p.add_argument('--python-only', action='store_true')
    p.add_argument('--fixture', type=Path)
    a = p.parse_args()
    if min(a.hidden, a.obs, a.actions, a.steps) < 1:
        p.error('Dimensions and steps must be positive')
    report = avg_transition_bridge_run(a.output, h=a.hidden, obs=a.obs, actions=a.actions, steps=a.steps, frac=a.frac, seed=a.seed, verilate=not a.python_only, fixture=a.fixture)
    print(json.dumps({k: report[k] for k in ('passed', 'steps', 'saturations', 'elapsed_seconds', 'rtl')}, indent=2))
    return 0 if report['passed'] else 1

def avg_rtl_session_bindings(model):
    values = []
    for role in ('actor', 'critic'):
        net = getattr(model, role)
        f = net.features
        for bank in ('w', 'm', 'v', 'g'):
            for (layer, rows) in enumerate(getattr(f, bank)):
                for (n, row) in enumerate(rows):
                    for (i, value) in enumerate(row):
                        values.append((f'dut.{role}.features.{bank}{layer}[{n}][{i}]', value))
            for (n, row) in enumerate(getattr(net, bank)):
                for (i, value) in enumerate(row):
                    values.append((f'dut.{role}.h{bank}[{n}][{i}]', value))
        for layer in range(2):
            for n in range(f.h):
                values.append((f'dut.{role}.features.bp{layer}[{n}]', f.bp))
        for n in range(len(net.w)):
            values.append((f'dut.{role}.hbp[{n}]', net.bp))
    for i in range(3):
        for name in ('count', 'mean', 'm2'):
            values.append((f'dut.scaler.{name}[{i}]', getattr(model.scaler, name)[i]))
    values.extend([('dut.scaler.episode_return', model.scaler.episode_return), ('sigma', model.scaler.sigma)])
    return values

def avg_rtl_session_set_controls(model, config):
    q = model.q
    model.alpha = q.encode(config['alpha'])
    model.gamma = q.encode(config['gamma'])
    for role in ('actor', 'critic'):
        getattr(model, role).features.lr = q.encode(config[role + '_lr'])

def avg_rtl_session_build(output, actor, critic, config, *, frac=40, timeout=180):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'manifest.json').exists():
        raise FileExistsError('Preserve completed simulator build')
    q = avg_tile_bridge_Fixed(frac)
    model = avg_transition_bridge_Learner(actor, critic, q)
    avg_rtl_session_set_controls(model, config)
    h = config['hidden_units']
    bench = avg_transition_bridge_TransitionBench(h, 3, 1, q)
    lines = bench.lines[:bench.lines.index('initial begin repeat(3)@(negedge clk);rst_n=1;')]
    lines = [line for line in lines if not line.startswith('always @(posedge clk)')]
    for (key, old) in [('alpha', 0.3), ('gamma', 0.99), ('actor_lr', 1.1e-05), ('critic_lr', 7.7e-05)]:
        lines = [line.replace(f'.{key}_i({avg_tile_bridge_literal(q.encode(old))})', f'.{key}_i({avg_tile_bridge_literal(q.encode(config[key]))})') for line in lines]
    lines += ['integer fd,scanned,role_id,layer_id,neuron_id,index_id,term_id; string command; q_t value;', 'task automatic pulse_act;', '@(negedge clk);bridge_act=1;@(negedge clk);bridge_act=0;', 'while(!bridge_done)@(negedge clk);endtask', 'task automatic pulse_update;', '@(negedge clk);bridge_update=1;@(negedge clk);bridge_update=0;', 'while(!bridge_done)@(negedge clk);endtask', 'task automatic dump_state; $write("STATE");']
    for (path, _) in avg_rtl_session_bindings(model):
        lines.append(f"""$write(" %032h",wide_t'({path}));""")
    lines += ['$write("\\n");$fflush();endtask', 'initial begin repeat(3)@(negedge clk);rst_n=1;', 'fd=$fopen("/dev/stdin","r");assert(fd!=0)else $fatal(1,"stdin unavailable");', '$display("READY");$fflush();', 'forever begin scanned=$fscanf(fd,"%s",command);if(scanned!=1)break;', 'if(command=="Q")break;', 'else if(command=="C")begin', 'scanned=$fscanf(fd,"%d %d %d %d %h",role_id,layer_id,neuron_id,index_id,value);', 'assert(scanned==5)else $fatal(1,"bad config");', '@(negedge clk);', 'if(role_id==0)begin actor_cfg=1;actor_layer=layer_id;actor_neuron=neuron_id;actor_index=index_id;actor_cfgvalue=value;end', 'else begin critic_cfg=1;critic_layer=layer_id;critic_neuron=neuron_id;critic_index=index_id;critic_cfgvalue=value;end', '@(negedge clk);actor_cfg=0;critic_cfg=0;$display("CONFIG");$fflush();end', 'else if(command=="A" || command=="E")begin', 'scanned=$fscanf(fd,"%h %h %h %h",observation[0],observation[1],observation[2],noise[0]);', 'assert(scanned==4)else $fatal(1,"bad action input");pulse_act;', 'if(command=="E")begin', f'@(negedge clk);actor_layer=2;actor_neuron=0;actor_index={h};actor_cfgvalue=dut.actor.hw[0][{h}];actor_cfg=1;', '@(negedge clk);actor_cfg=0;end', '$display("ACTION %016h %016h",action_value[0],lp);$fflush();end', 'else if(command=="U")begin', 'scanned=$fscanf(fd,"%h %h %h %h %h %d",nobs[0],nobs[1],nobs[2],nnoise[0],reward,term_id);', 'assert(scanned==6)else $fatal(1,"bad update input");terminated=(term_id!=0);pulse_update;', '$display("UPDATE %016h %016h %016h %032h",td,sigma,policy_loss,critic_loss);$fflush();end', 'else if(command=="S")dump_state;', 'else $fatal(1,"Unknown command");', 'end $fclose(fd);$finish;end endmodule']
    tb = output / 'tb.sv'
    tb.write_text('\n'.join(lines) + '\n')
    sources = []
    for source in [*avg_transition_bridge_SOURCES, Path(__file__).resolve(), ROOT / 'scripts/main_flow.py', ROOT / 'scripts/main_flow.py', ROOT / 'scripts/main_flow.py', ROOT / 'scripts/main_flow.py']:
        dest = output / 'sources' / source.name
        dest.parent.mkdir(exist_ok=True)
        shutil.copyfile(source, dest)
        sources.append(dest)
    cmd = ['verilator', '--binary', '--timing', '--assert', '--top-module', 'tb', '-j', '4', f'-DAVG_FRAC={frac}', '-CFLAGS', '-O2', '--Mdir', str(output / 'obj'), *[str(output / 'sources' / p.name) for p in avg_transition_bridge_SOURCES], str(tb)]
    start = time.monotonic()
    with (output / 'build.log').open('w') as f:
        result = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env={**os.environ, 'LC_ALL': 'C', 'LANG': 'C'}, timeout=timeout)
    if result.returncode:
        raise RuntimeError(f'Verilator build failed: {output}/build.log')
    manifest = {'schema': 'avg-live-rtl-server-v1', 'config': config, 'frac': frac, 'build_seconds': time.monotonic() - start, 'command': cmd, 'state_paths': [p for (p, _) in avg_rtl_session_bindings(model)], 'hashes': {str(p.relative_to(output)): hashlib.sha256(p.read_bytes()).hexdigest() for p in [tb, *sources, output / 'obj/Vtb']}}
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return output

class avg_rtl_session_RTLSession:

    def __init__(self, build_dir, *, timeout=30):
        self.build_dir = Path(build_dir).resolve()
        self.manifest = json.loads((self.build_dir / 'manifest.json').read_text())
        for (name, digest) in self.manifest['hashes'].items():
            if hashlib.sha256((self.build_dir / name).read_bytes()).hexdigest() != digest:
                raise ValueError('Simulator evidence hash mismatch: ' + name)
        self.q = avg_tile_bridge_Fixed(self.manifest['frac'])
        self.timeout = timeout
        self.responses = queue.Queue()
        self.checks = 0
        self.commands = 0
        self.log = (self.build_dir / f'session_{time.time_ns()}.log').open('w')
        self.process = subprocess.Popen([str(self.build_dir / 'obj/Vtb')], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env={**os.environ, 'LC_ALL': 'C', 'LANG': 'C'})

        def reader():
            for line in self.process.stdout:
                self.log.write(line)
                self.responses.put(line.strip())
            self.responses.put(None)
        self.thread = threading.Thread(target=reader, daemon=True)
        self.thread.start()
        self.receive('READY')

    def receive(self, prefix):
        while True:
            try:
                line = self.responses.get(timeout=self.timeout)
            except queue.Empty:
                self.close()
                raise TimeoutError('RTL response timed out: ' + prefix)
            if line is None:
                raise RuntimeError('RTL exited before ' + prefix)
            if line == prefix or line.startswith(prefix + ' '):
                return line.split()[1:]
            if 'Error' in line or 'fatal' in line:
                raise RuntimeError(line)

    def command(self, line, prefix):
        self.process.stdin.write(line + '\n')
        self.process.stdin.flush()
        self.commands += 1
        return self.receive(prefix)

    def configure(self, model):
        for (rid, role) in enumerate(('actor', 'critic')):
            net = getattr(model, role)
            for (layer, rows) in [*enumerate(net.features.w), (2, net.w)]:
                for (n, row) in enumerate(rows):
                    for (i, value) in enumerate(row):
                        self.command(f'C {rid} {layer} {n} {i} {value & (1 << 64) - 1:016x}', 'CONFIG')

    def act(self, obs, noise, *, evaluate=False):
        raw = [self.q.encode(v) for v in [*obs, noise]]
        result = self.command(('E' if evaluate else 'A') + ' ' + ' '.join((f'{v & (1 << 64) - 1:016x}' for v in raw)), 'ACTION')
        return [int(v, 16) - (1 << 64) if int(v, 16) & 1 << 63 else int(v, 16) for v in result]

    def update(self, nobs, noise, reward, terminated):
        raw = [self.q.encode(v) for v in [*nobs, noise, reward]]
        return self.command('U ' + ' '.join((f'{v & (1 << 64) - 1:016x}' for v in raw)) + f' {int(terminated)}', 'UPDATE')

    def state(self):
        return self.command('S', 'STATE')

    def check_state(self, model):
        expected = avg_rtl_session_bindings(model)
        actual = self.state()
        if len(actual) != len(expected):
            raise AssertionError('State response length mismatch')
        for (got, (path, want)) in zip(actual, expected):
            if int(got, 16) != want & (1 << 128) - 1:
                raise AssertionError(f'{path}: RTL {got} != integer {want}')
        self.checks += len(actual)
        return hashlib.sha256(' '.join(actual).encode()).hexdigest()

    def close(self):
        if getattr(self, 'process', None) is not None:
            if self.process.poll() is None:
                try:
                    self.process.stdin.write('Q\n')
                    self.process.stdin.flush()
                    self.process.wait(timeout=5)
                except (BrokenPipeError, subprocess.TimeoutExpired):
                    self.process.kill()
                    self.process.wait(timeout=5)
            self.thread.join(timeout=2)
            self.process.stdout.close()
            self.process.stdin.close()
            self.log.close()
            self.process = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

def avg_rtl_session_cli():
    import torch
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=ROOT / 'runs/avg_live_rtl_build')
    p.add_argument('--actor-lr', type=float, default=0.0003)
    p.add_argument('--critic-lr', type=float, default=0.0021)
    p.add_argument('--alpha', type=float, default=0.03)
    p.add_argument('--hidden',type=int,default=3)
    p.add_argument('--gamma',type=float,default=.99)
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(7)
    config = AVGConfig(obs_dim=3, action_dim=1, hidden_units=a.hidden, actor_lr=a.actor_lr, critic_lr=a.critic_lr, alpha=a.alpha, gamma=a.gamma)
    agent = TinyAVG(config)
    from dataclasses import asdict
    avg_rtl_session_build(a.output, agent.actor.state_dict(), agent.critic.state_dict(), asdict(config))
    print(a.output)

def avg_pendulum_fixed_demo_evaluate(model, seeds):
    before = avg_rtl_session_bindings(model)
    env = make_pendulum_env('balance')
    returns = []
    lengths = []
    try:
        for seed in seeds:
            (raw, _) = env.reset(seed=seed)
            total = 0.0
            for step in range(200):
                model.actor.forward(pendulum_observation(raw))
                model.sample.forward(model.actor.output, [0])
                action = np.array([2 * model.q.decode(model.sample.action[0])], dtype=np.float32)
                (raw, reward, term, trunc, _) = env.step(action)
                total += reward
                if term or trunc:
                    break
            returns.append(total)
            lengths.append(step + 1)
        if before != avg_rtl_session_bindings(model):
            raise AssertionError('Integer evaluation changed adaptive state')
    finally:
        env.close()
    return {'mean': float(np.mean(returns)), 'returns': returns, 'lengths': lengths}

def avg_pendulum_fixed_demo_run(output, *, seeds=(7,), steps=40000, eval_every=10000, actor_lr=0.0003, critic_lr=0.0021, alpha=0.001, eval_seed_start=10000):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'protocol.json').exists():
        raise FileExistsError('Choose a fresh output directory')
    config = AVGConfig(obs_dim=3, action_dim=1, hidden_units=3, actor_lr=actor_lr, critic_lr=critic_lr, alpha=alpha)
    protocol = {'schema': 'avg-integer-balance-gate-v1', 'config': asdict(config), 'seeds': list(seeds), 'steps': steps, 'eval_every': eval_every, 'evaluation_seeds': list(range(eval_seed_start, eval_seed_start + 10)), 'reward_scale': 0.1, 'frac': 40, 'task': 'Explicit UprightBalance wrapper; same definition as avg_replication.py', 'gate': {'minimum_seeds': 3, 'fraction_improved_by_50': 2 / 3, 'minimum_mean_improvement': 75.0, 'minimum_final_mean': 150.0}, 'scope': 'Integer software only; no RTL behavioral claim'}
    sources = output / 'sources'
    sources.mkdir()
    for name in ('main_flow.py', 'avg_replication.py', 'main_flow.py', 'main_flow.py', 'main_flow.py', 'main_flow.py', 'main_flow.py', 'avg_replication.py'):
        shutil.copyfile(ROOT / 'scripts' / name, sources / name)
    protocol['source_sha256'] = {str(p.relative_to(output)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources.iterdir()}
    (output / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
    torch.set_num_threads(1)
    start = time.monotonic()
    results = []
    for seed in seeds:
        torch.manual_seed(seed)
        initial = TinyAVG(config)
        q = avg_tile_bridge_Fixed(40)
        model = avg_transition_bridge_Learner(initial.actor.state_dict(), initial.critic.state_dict(), q)
        avg_rtl_session_set_controls(model, asdict(config))
        initial_eval = avg_pendulum_fixed_demo_evaluate(model, protocol['evaluation_seeds'])
        history = [{'step': 0, 'evaluation': initial_eval}]
        env = make_pendulum_env('balance')
        (raw, _) = env.reset(seed=seed)
        obs = pendulum_observation(raw)
        trajectory = hashlib.sha256()
        directory = output / f'seed_{seed}'
        directory.mkdir()
        try:
            for step in range(1, steps + 1):
                noise = float(torch.randn(1, 1)[0, 0])
                nn = float(torch.randn(1, 1)[0, 0])
                model.act(obs, [noise])
                action = np.array([2 * q.decode(model.action[0])], dtype=np.float32)
                (raw, reward, term, trunc, _) = env.step(action)
                nobs = pendulum_observation(raw)
                row = [step, obs.tolist(), noise, model.action[0], nobs.tolist(), nn, float(reward), bool(term), bool(trunc)]
                trajectory.update((json.dumps(row) + '\n').encode())
                model.update(nobs, [nn], float(reward) * 0.1, term)
                if q.saturations:
                    raise FloatingPointError(f'Integer saturation at seed {seed} step {step}')
                if term or trunc:
                    (raw, _) = env.reset()
                    obs = pendulum_observation(raw)
                else:
                    obs = nobs
                if step % eval_every == 0 or step == steps:
                    final = avg_pendulum_fixed_demo_evaluate(model, protocol['evaluation_seeds'])
                    history.append({'step': step, 'evaluation': final})
                    state = {p: f'{v & (1 << 128) - 1:032x}' for (p, v) in avg_rtl_session_bindings(model)}
                    (directory / f'state_{step}.json').write_text(json.dumps(state) + '\n')
                    (directory / 'evaluations.json').write_text(json.dumps(history, indent=2) + '\n')
                    print(json.dumps({'seed': seed, 'step': step, 'integer_evaluation_mean': final['mean'], 'elapsed_seconds': round(time.monotonic() - start, 1)}), flush=True)
        finally:
            env.close()
        results.append({'seed': seed, 'initial_mean': initial_eval['mean'], 'final_mean': final['mean'], 'improvement': final['mean'] - initial_eval['mean'], 'history': history, 'trajectory_sha256': trajectory.hexdigest(), 'saturations': q.saturations})
    mean = float(np.mean([r['final_mean'] for r in results]))
    improvement = float(np.mean([r['improvement'] for r in results]))
    fraction = sum((r['improvement'] >= 50 for r in results)) / len(results)
    audit = {'schema': 'avg-integer-balance-result-v1', 'passed': len(results) >= 3 and mean >= 150 and (improvement >= 75) and (fraction >= 2 / 3), 'seeds': results, 'mean_final_return': mean, 'mean_improvement': improvement, 'fraction_improved': fraction, 'elapsed_seconds': time.monotonic() - start, 'protocol_sha256': hashlib.sha256((output / 'protocol.json').read_bytes()).hexdigest()}
    (output / 'audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    return audit

def avg_pendulum_fixed_demo_cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seeds', type=int, nargs='+', default=[7])
    p.add_argument('--steps', type=int, default=40000)
    p.add_argument('--eval-every', type=int, default=10000)
    p.add_argument('--actor-lr', type=float, default=0.0003)
    p.add_argument('--critic-lr', type=float, default=0.0021)
    p.add_argument('--alpha', type=float, default=0.001)
    p.add_argument('--eval-seed-start', type=int, default=10000)
    a = p.parse_args()
    if min(a.steps, a.eval_every) < 1:
        p.error('Steps and evaluation interval must be positive')
    r = avg_pendulum_fixed_demo_run(a.output, seeds=a.seeds, steps=a.steps, eval_every=a.eval_every, actor_lr=a.actor_lr, critic_lr=a.critic_lr, alpha=a.alpha, eval_seed_start=a.eval_seed_start)
    print(json.dumps({k: v for (k, v) in r.items() if k != 'seeds'}, indent=2))
    raise SystemExit(0 if r['passed'] else 1)

def avg_pendulum_rtl_demo_evaluate(session, model, seeds, task):
    before = session.state()
    session.check_state(model)
    env = make_pendulum_env(task)
    returns = []
    lengths = []
    trajectory = []
    q = model.q
    try:
        for seed in seeds:
            (raw, _) = env.reset(seed=int(seed))
            total = 0.0
            for step in range(200):
                obs = pendulum_observation(raw)
                model.actor.forward(obs)
                model.sample.forward(model.actor.output, [0])
                (action, lp) = session.act(obs, 0.0, evaluate=True)
                if [action, lp] != [model.sample.action[0], model.sample.log_prob]:
                    raise AssertionError('RTL evaluation action differs from integer model')
                session.checks += 2
                physical = np.array([2 * q.decode(action)], dtype=np.float32)
                (nxt, r, term, trunc, _) = env.step(physical)
                total += r
                trajectory.append({'episode_seed': int(seed), 'step': step, 'observation': raw.tolist(), 'action': q.decode(action), 'reward': float(r), 'next_observation': nxt.tolist(), 'terminated': bool(term), 'truncated': bool(trunc)})
                raw = nxt
                if term or trunc:
                    break
            returns.append(total)
            lengths.append(step + 1)
        if before != session.state():
            raise AssertionError('Evaluation modified weights, gradients, optimizer or scaler state')
        session.check_state(model)
    finally:
        env.close()
    return {'returns': returns, 'lengths': lengths, 'mean': float(np.mean(returns)), 'std': float(np.std(returns)), 'trajectory': trajectory, 'adaptive_state_unchanged': True}

def avg_pendulum_rtl_demo_state_checkpoint(path, session, model, step):
    digest = session.check_state(model)
    entries = avg_rtl_session_bindings(model)
    state = {'step': step, 'rtl_state_sha256': digest, 'state': {p: f'{v & (1 << 128) - 1:032x}' for (p, v) in entries}}
    path.write_text(json.dumps(state, indent=2) + '\n')
    return digest

def avg_pendulum_rtl_demo_run(output, build_dir, *, seeds=(31, 43, 59), steps=40000, eval_every=10000, state_every=100, task='balance', reward_scale=0.1, eval_seed_start=20000):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'protocol.json').exists():
        raise FileExistsError('Choose a fresh output directory')
    build_dir = Path(build_dir).resolve()
    manifest = json.loads((build_dir / 'manifest.json').read_text())
    config = manifest['config']
    torch.set_num_threads(1)
    minimum_improvement = 75.0 if task == 'balance' else 200.0
    minimum_return = 150.0 if task == 'balance' else -500.0
    seed_improvement = 50.0 if task == 'balance' else 200.0
    protocol = {'schema': 'avg-live-rtl-pendulum-v1', 'task': task, 'config': config, 'training_seeds': list(seeds), 'steps_per_seed': steps, 'evaluation_every': eval_every, 'state_check_every': state_every, 'evaluation_seeds': list(range(eval_seed_start, eval_seed_start + 10)), 'reward_scale': reward_scale, 'observation': '[cos(theta), sin(theta), angular_velocity/8]', 'physical_action': '2 * RTL tanh output', 'controller': 'avg_transition.sv in a persistent clocked Verilator process; all online updates in RTL', 'checker': 'Independent integer model receives the exact hardware-caused transition; never writes learned state', 'initialization': 'Untrained TinyAVG random weights only; zero moments/statistics; no software-trained weights', 'evaluation': 'RTL action with zero noise, no optimizer/scaler update; complete adaptive-state equality checked before/after', 'evaluation_context': 'Idempotent write of existing actor bias through existing cfg interface discards pending action; no value changes', 'gate': {'minimum_seed_count': 3, 'minimum_fraction_improved': 2 / 3, 'per_seed_improvement': seed_improvement, 'minimum_mean_paired_improvement': minimum_improvement, 'minimum_final_mean_return': minimum_return}, 'build_manifest': str(build_dir / 'manifest.json'), 'build_manifest_sha256': hashlib.sha256((build_dir / 'manifest.json').read_bytes()).hexdigest(), 'limitations': ['RTL simulation, not FPGA or fabricated silicon.', 'Supplied host Gaussian noise and simulated physics.', 'Explicit upright-balancing variant is not standard Pendulum swing-up.' if task == 'balance' else 'Standard Pendulum-v1.']}
    sources = output / 'sources'
    sources.mkdir()
    import shutil
    for source in [Path(__file__).resolve(), ROOT / 'scripts/avg_replication.py', ROOT / 'scripts/main_flow.py']:
        shutil.copyfile(source, sources / source.name)
    protocol['source_sha256'] = {str(p.relative_to(output)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources.iterdir()}
    (output / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
    results = []
    start = time.monotonic()
    failure = None
    try:
        for seed in seeds:
            torch.manual_seed(seed)
            initial = TinyAVG(AVGConfig(**config))
            q = avg_tile_bridge_Fixed(manifest['frac'])
            model = avg_transition_bridge_Learner(initial.actor.state_dict(), initial.critic.state_dict(), q)
            avg_rtl_session_set_controls(model, config)
            directory = output / f'seed_{seed}'
            directory.mkdir()
            history = []
            updates = 0
            checks = 0
            env = make_pendulum_env(task)
            with avg_rtl_session_RTLSession(build_dir) as session:
                session.configure(model)
                avg_pendulum_rtl_demo_state_checkpoint(directory / 'initial_state.json', session, model, 0)
                baseline = avg_pendulum_rtl_demo_evaluate(session, model, protocol['evaluation_seeds'], task)
                (directory / 'baseline.json').write_text(json.dumps(baseline) + '\n')
                history.append({'step': 0, 'mean': baseline['mean'], 'lengths': baseline['lengths'], 'returns': baseline['returns']})
                print(json.dumps({'seed': seed, 'step': 0, 'rtl_evaluation_mean': baseline['mean']}), flush=True)
                (raw, _) = env.reset(seed=seed)
                obs = pendulum_observation(raw)
                try:
                    with (directory / 'transitions.jsonl').open('w') as log:
                        for step in range(1, steps + 1):
                            noise = float(torch.randn(1, 1)[0, 0])
                            next_noise = float(torch.randn(1, 1)[0, 0])
                            (hardware_action, lp) = session.act(obs, noise)
                            physical = np.array([2 * q.decode(hardware_action)], dtype=np.float32)
                            (nraw, reward, term, trunc, _) = env.step(physical)
                            nobs = pendulum_observation(nraw)
                            model.act(obs, [noise])
                            if [hardware_action, lp] != [model.action[0], model.log_prob]:
                                raise AssertionError('RTL training action differs from checker')
                            session.checks += 2
                            actual = session.update(nobs, next_noise, float(reward) * reward_scale, term)
                            model.update(nobs, [next_noise], float(reward) * reward_scale, term)
                            expected = [model.td_error, model.scaler.sigma, model.policy_loss, model.critic_loss]
                            for (i, (got, want)) in enumerate(zip(actual, expected)):
                                if int(got, 16) != want & (1 << (128 if i == 3 else 64)) - 1:
                                    raise AssertionError(f'Transition output {i} differs at step {step}')
                            session.checks += 4
                            updates += 1
                            if q.saturations or session.q.saturations:
                                raise FloatingPointError('Fixed-point saturation in live trajectory')
                            if step <= 10 or step % state_every == 0:
                                session.check_state(model)
                            log.write(json.dumps({'step': step, 'observation': obs.tolist(), 'noise': noise, 'action_raw': hardware_action, 'action': q.decode(hardware_action), 'next_observation': nobs.tolist(), 'next_noise': next_noise, 'reward': float(reward), 'learning_reward': float(reward) * reward_scale, 'terminated': bool(term), 'truncated': bool(trunc)}) + '\n')
                            if term or trunc:
                                (raw, _) = env.reset()
                                obs = pendulum_observation(raw)
                            else:
                                obs = nobs
                            if step % eval_every == 0 or step == steps:
                                avg_pendulum_rtl_demo_state_checkpoint(directory / f'state_{step}.json', session, model, step)
                                final = avg_pendulum_rtl_demo_evaluate(session, model, protocol['evaluation_seeds'], task)
                                (directory / f'evaluation_{step}.json').write_text(json.dumps(final) + '\n')
                                history.append({'step': step, 'mean': final['mean'], 'lengths': final['lengths'], 'returns': final['returns']})
                                (directory / 'evaluations.json').write_text(json.dumps(history, indent=2) + '\n')
                                log.flush()
                                print(json.dumps({'seed': seed, 'step': step, 'rtl_evaluation_mean': final['mean'], 'exact_checks': session.checks, 'elapsed_seconds': round(time.monotonic() - start, 1)}), flush=True)
                        checks = session.checks
                finally:
                    env.close()
            results.append({'seed': seed, 'updates': updates, 'exact_checks': checks, 'zero_saturations': q.saturations == 0, 'initial_mean': baseline['mean'], 'final_mean': final['mean'], 'improvement': final['mean'] - baseline['mean'], 'history': history})
    except Exception as error:
        failure = {'type': type(error).__name__, 'message': str(error), 'traceback': traceback.format_exc()}
    fraction = sum((r['improvement'] >= seed_improvement for r in results)) / len(results) if results else 0.0
    improvement = float(np.mean([r['improvement'] for r in results])) if results else None
    final_mean = float(np.mean([r['final_mean'] for r in results])) if results else None
    behavioral_pass = not failure and len(results) >= 3 and (fraction >= 2 / 3) and (improvement >= minimum_improvement) and (final_mean >= minimum_return)
    audit = {'schema': 'avg-live-rtl-pendulum-result-v1', 'passed': behavioral_pass, 'integration_passed': failure is None, 'failure': failure, 'seeds': results, 'fraction_improved': fraction, 'mean_paired_improvement': improvement, 'mean_final_return': final_mean, 'elapsed_seconds': time.monotonic() - start, 'protocol_sha256': hashlib.sha256((output / 'protocol.json').read_bytes()).hexdigest(), 'scope': 'Live clocked RTL learning with hardware actions driving environment; functional simulation only'}
    audit['evidence_sha256'] = {str(p.relative_to(output)): hashlib.sha256(p.read_bytes()).hexdigest() for p in output.rglob('*') if p.is_file() and p.name != 'audit.json'}
    (output / 'audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    return audit

def avg_pendulum_rtl_demo_cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=ROOT / 'runs/avg_balance_rtl_demo')
    p.add_argument('--build-dir', type=Path, required=True)
    p.add_argument('--seeds', type=int, nargs='+', default=[31, 43, 59])
    p.add_argument('--steps', type=int, default=40000)
    p.add_argument('--eval-every', type=int, default=10000)
    p.add_argument('--state-every', type=int, default=100)
    p.add_argument('--task', choices=['balance', 'swingup'], default='balance')
    p.add_argument('--eval-seed-start', type=int, default=20000)
    a = p.parse_args()
    if min(a.steps, a.eval_every, a.state_every) < 1:
        p.error('Step and interval values must be positive')
    r = avg_pendulum_rtl_demo_run(a.output, a.build_dir, seeds=a.seeds, steps=a.steps, eval_every=a.eval_every, state_every=a.state_every, task=a.task, eval_seed_start=a.eval_seed_start)
    print(json.dumps({k: v for (k, v) in r.items() if k not in ('seeds', 'evidence_sha256')}, indent=2))
    raise SystemExit(0 if r['passed'] else 1)

def avg_demo_numerics_signed(raw):
    n = int(raw, 16)
    return n - (1 << 128) if n & 1 << 127 else n

def avg_demo_numerics_reconstruct(state, role, config, q):
    values = {p: avg_demo_numerics_signed(v) for (p, v) in state.items()}
    h = config['hidden_units']
    inputs = 3 if role == 'actor' else 4
    params = {}
    grads = {}
    lr = q.encode(config[role + '_lr'])
    eps = q.encode(1e-08)
    for (layer, fan, count) in [(0, inputs, h), (1, h, h), (2, h, 2 if role == 'actor' else 1)]:
        rows = []
        grows = []
        for n in range(count):
            base = f'dut.{role}.features.' if layer < 2 else f'dut.{role}.'
            prefix = lambda bank: base + (f'{bank}{layer}[{n}]' if layer < 2 else f'h{bank}[{n}]')
            bp = values[base + (f'bp{layer}[{n}]' if layer < 2 else f'hbp[{n}]')]
            row = []
            grow = []
            for i in range(fan + 1):
                weight = values[prefix('w') + f'[{i}]']
                g = values[prefix('g') + f'[{i}]']
                v = values[prefix('v') + f'[{i}]']
                vhat = (v << q.frac) // (q.one - bp)
                delta = q.mul(lr, q.div(g, q.add(q.root(vhat), eps)))
                row.append((weight + delta) / q.one)
                grow.append(g / q.one)
            rows.append(row)
            grows.append(grow)
        if layer < 2:
            name = f'features.{2 * layer}'
            t = torch.tensor(rows, dtype=torch.float64)
            g = torch.tensor(grows, dtype=torch.float64)
            params[name + '.weight'] = t[:, :-1].clone().requires_grad_()
            params[name + '.bias'] = t[:, -1].clone().requires_grad_()
            grads[name + '.weight'] = g[:, :-1]
            grads[name + '.bias'] = g[:, -1]
        else:
            for (n, name) in enumerate(('mean', 'log_std') if role == 'actor' else ('value',)):
                params[name + '.weight'] = torch.tensor([rows[n][:-1]], dtype=torch.float64, requires_grad=True)
                params[name + '.bias'] = torch.tensor([rows[n][-1]], dtype=torch.float64, requires_grad=True)
                grads[name + '.weight'] = torch.tensor([grows[n][:-1]], dtype=torch.float64)
                grads[name + '.bias'] = torch.tensor([grows[n][-1]], dtype=torch.float64)
    return (params, grads)

def avg_demo_numerics_audit(run_dir):
    run_dir = Path(run_dir).resolve()
    protocol = json.loads((run_dir / 'protocol.json').read_text())
    if protocol.get('backend') == 'rtl' and any(run_dir.glob('worker_*/audit.json')):
        children = [avg_demo_numerics_audit(run_dir / f'worker_{seed}') for seed in protocol['training_seeds']]
        result = {'schema': 'avg-live-gradient-numerics-v1', 'passed': all((c['passed'] for c in children)), 'rows': [row for child in children for row in child['rows']], 'scope': 'Recorded gradients at identical reconstructed pre-update state, across independent RTL workers'}
        (run_dir / 'gradient_numerics.json').write_text(json.dumps(result, indent=2) + '\n')
        return result
    config = protocol['config']
    q = avg_tile_bridge_Fixed(40)
    rows = []
    torch.set_num_threads(1)
    for directory in sorted(run_dir.glob('seed_*')):
        checkpoints = {int(p.stem.split('_')[1]): p for p in directory.glob('state_*.json')}
        transitions = {}
        with (directory / 'transitions.jsonl').open() as f:
            for line in f:
                row = json.loads(line)
                if isinstance(row,list):
                    step,obs,noise,action,nobs,nnoise,reward,term,trunc=row
                    row={'step':step,'observation':obs,'noise':noise,'next_observation':nobs,'next_noise':nnoise,
                         'learning_reward':reward,'terminated':term,'truncated':trunc}
                if row['step'] in checkpoints:
                    transitions[row['step']] = row
        for (step, path) in sorted(checkpoints.items()):
            state = json.loads(path.read_text())['state']
            t = transitions[step]
            (actor, ag) = avg_demo_numerics_reconstruct(state, 'actor', config, q)
            (critic, cg) = avg_demo_numerics_reconstruct(state, 'critic', config, q)
            obs = torch.tensor(t['observation'], dtype=torch.float64)
            nx = torch.tensor(t['next_observation'], dtype=torch.float64)
            (action, lp) = avg_transition_bridge_float_sample(actor, obs, torch.tensor([t['noise']], dtype=torch.float64))
            (pq, _) = avg_head_bridge_float_graph(critic, 'critic', torch.cat((obs, action)))
            actor_loss = config['alpha'] * lp - pq.sum()
            actual_ag = dict(zip(actor, torch.autograd.grad(actor_loss, tuple(actor.values()))))
            with torch.no_grad():
                (na, nlp) = avg_transition_bridge_float_sample(actor, nx, torch.tensor([t['next_noise']], dtype=torch.float64))
                (nq, _) = avg_head_bridge_float_graph(critic, 'critic', torch.cat((nx, na)))
                target = t['learning_reward'] + (0.0 if t['terminated'] else config['gamma']) * (nq - config['alpha'] * nlp)
            (cq, _) = avg_head_bridge_float_graph(critic, 'critic', torch.cat((obs, action.detach())))
            sigma = avg_demo_numerics_signed(state['sigma']) / q.one
            critic_loss = ((target - cq) / sigma).square().sum()
            actual_cg = dict(zip(critic, torch.autograd.grad(critic_loss, tuple(critic.values()))))
            checks = {role + '.' + name: avg_transition_bridge_compare(values[name], oracle[name]) for (role, values, oracle) in [('actor', ag, actual_ag), ('critic', cg, actual_cg)] for name in values}
            row = {'seed': int(directory.name.split('_')[1]), 'step': step, 'passed': all((c['passed'] for c in checks.values())), 'checks': checks}
            rows.append(row)
    result = {'schema': 'avg-live-gradient-numerics-v1', 'passed': all((r['passed'] for r in rows)), 'rows': rows, 'scope': 'Recorded-update gradients, float64 at the same reconstructed pre-update fixed-point parameter state; not autonomous trajectory parity'}
    (run_dir / 'gradient_numerics.json').write_text(json.dumps(result, indent=2) + '\n')
    return result

def avg_demo_numerics_cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run', type=Path)
    a = p.parse_args()
    r = avg_demo_numerics_audit(a.run)
    print(json.dumps({'passed': r['passed'], 'rows': [{k: v for (k, v) in row.items() if k != 'checks'} for row in r['rows']]}, indent=2))
    raise SystemExit(0 if r['passed'] else 1)

def avg_demo_equivalence_load(path):
    return json.loads(path.read_text())

def avg_demo_equivalence_verify(integer, rtl):
    integer = Path(integer).resolve()
    rtl = Path(rtl).resolve()
    reference = avg_demo_equivalence_load(integer / 'audit.json')
    if reference.get('schema')=='avg-normalized-pendulum-concurrent-result-v1':
        return normalized_pendulum_equivalence(integer,rtl)
    hardware = avg_demo_equivalence_load(rtl / 'audit.json')
    expected = {r['seed']: r for r in reference['seeds']}
    results = []
    if set(expected) != {r['seed'] for r in hardware['seeds']}:
        raise AssertionError('Training seed sets differ')
    for row in hardware['seeds']:
        seed = row['seed']
        source = integer / f'seed_{seed}'
        actual = rtl / f'seed_{seed}'
        checkpoints = 0
        for path in sorted(actual.glob('state_*.json')):
            wanted = avg_demo_equivalence_load(source / path.name)
            got = avg_demo_equivalence_load(path)['state']
            if wanted != got:
                raise AssertionError(f'Adaptive state differs: seed {seed}, {path.name}')
            checkpoints += 1
        digest = hashlib.sha256()
        count = 0
        with (actual / 'transitions.jsonl').open() as f:
            for line in f:
                t = json.loads(line)
                canonical = [t['step'], t['observation'], t['noise'], t['action_raw'], t['next_observation'], t['next_noise'], t['reward'], t['terminated'], t['truncated']]
                digest.update((json.dumps(canonical) + '\n').encode())
                count += 1
        if digest.hexdigest() != expected[seed]['trajectory_sha256']:
            raise AssertionError(f'Autonomous trajectory differs: seed {seed}')
        history = [h['mean'] for h in row['history']]
        wanted = [h.get('mean', h.get('evaluation', {}).get('mean')) for h in expected[seed]['history']]
        if history != wanted:
            raise AssertionError(f'Evaluation history differs: seed {seed}')
        results.append({'seed': seed, 'transitions': count, 'checkpoints': checkpoints, 'trajectory_sha256': digest.hexdigest(), 'exact_evaluation_history': True})
    report = {'schema': 'avg-autonomous-integer-rtl-equivalence-v1', 'passed': True, 'seeds': results, 'matched_transitions': sum((r['transitions'] for r in results)), 'matched_complete_state_checkpoints': sum((r['checkpoints'] for r in results)), 'integer_audit_sha256': hashlib.sha256((integer / 'audit.json').read_bytes()).hexdigest(), 'rtl_audit_sha256': hashlib.sha256((rtl / 'audit.json').read_bytes()).hexdigest(), 'scope': 'Same observations, actions, noise, rewards, termination/truncation, complete state and evaluation histories in independently run closed loops'}
    (rtl / 'integer_equivalence.json').write_text(json.dumps(report, indent=2) + '\n')
    return report

def avg_demo_equivalence_cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--integer', type=Path, required=True)
    p.add_argument('--rtl', type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(avg_demo_equivalence_verify(a.integer, a.rtl), indent=2))




def avg_demo_presentation_load(path):
    return json.loads(Path(path).read_text())

def avg_demo_presentation_presentation(software, rtl, output):
    os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'avg-demo-matplotlib'))
    os.environ.setdefault('XDG_CACHE_HOME', str(Path(tempfile.gettempdir()) / 'avg-demo-font-cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image, ImageDraw, ImageFont
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'manifest.json').exists():
        raise FileExistsError('Choose a fresh presentation output directory')
    software = Path(software).resolve()
    rtl = Path(rtl).resolve()
    sw = avg_demo_presentation_load(software / 'audit.json')
    hw = avg_demo_presentation_load(rtl / 'audit.json')
    protocol = avg_demo_presentation_load(rtl / 'protocol.json')
    if not hw['seeds']:
        raise ValueError('No completed RTL seed to present')
    seed = protocol['training_seeds'][0]
    if not any((s['seed'] == seed for s in hw['seeds'])):
        raise ValueError('First predeclared RTL seed incomplete')
    results = [s for s in hw['seeds'] if s['seed'] == seed][0]
    seed_dir = rtl / f'seed_{seed}'
    baseline = avg_demo_presentation_load(seed_dir / 'baseline.json')
    trained = avg_demo_presentation_load(seed_dir / f"evaluation_{results['updates']}.json")
    first_episode = protocol['evaluation_seeds'][0]
    a = [r for r in baseline['trajectory'] if r['episode_seed'] == first_episode]
    b = [r for r in trained['trajectory'] if r['episode_seed'] == first_episode]
    traces = {'initial': a, 'trained': b, 'seed': seed, 'episode_seed': first_episode}
    evaluation_traces = {}
    for path in sorted(seed_dir.glob('evaluation_*.json'), key=lambda p: int(p.stem.split('_')[1])):
        evaluation_traces[path.stem.split('_')[1]] = [r for r in avg_demo_presentation_load(path)['trajectory'] if r['episode_seed'] == first_episode]
    (output / 'trajectories.json').write_text(json.dumps(traces) + '\n')
    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
    (fig, axes) = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    colors = ['#1769aa', '#b35a00', '#16834a']
    for (ax, report, label) in zip(axes, [sw, hw], ['Software AVG', 'Clocked RTL AVG']):
        for (i, row) in enumerate(report['seeds']):
            history = row['history']
            x = [v['step'] for v in history]
            y = [v['evaluation']['mean'] if 'evaluation' in v else v['mean'] for v in history]
            ax.plot(x, y, 'o-', label=f"Seed {row['seed']}", color=colors[i % len(colors)], markersize=4)
        ax.axhline(150, color='#777', linestyle='--', linewidth=1, label='Declared final mean threshold')
        ax.set(title=label, xlabel='Online learning updates', ylabel='Evaluation return (maximum 200)', ylim=(-10, 210))
        ax.legend(fontsize=8)
        ax.grid(alpha=0.15)
    fig.suptitle('Tiny AVG: explicit upright-balancing task, three neurons per hidden layer')
    fig.savefig(output / 'learning_curves.png', dpi=180)
    plt.close(fig)
    (fig, ax) = plt.subplots(figsize=(8, 4), constrained_layout=True)
    rows = hw['seeds']
    x = np.arange(len(rows))
    width = 0.35
    ax.bar(x - width / 2, [r['initial_mean'] for r in rows], width, label='Frozen initial policy', color='#8c98a8')
    ax.bar(x + width / 2, [r['final_mean'] for r in rows], width, label='Final RTL-learned policy', color='#1769aa')
    ax.set(xticks=x, xticklabels=[f"Seed {r['seed']}" for r in rows], ylabel='Mean evaluation return', ylim=(-10, 210), title='Same ten evaluation resets; deterministic actions; learning disabled')
    ax.legend()
    ax.grid(axis='y', alpha=0.15)
    fig.savefig(output / 'before_after.png', dpi=180)
    plt.close(fig)
    checkpoints = sorted(seed_dir.glob('state_*.json'), key=lambda p: int(p.stem.split('_')[1]))
    initial = avg_demo_presentation_load(seed_dir / 'initial_state.json')['state']

    def signed(raw):
        n = int(raw, 16)
        return n - (1 << 128) if n & 1 << 127 else n
    qscale = 2 ** 40
    weight_paths = [p for p in initial if any((k in p for k in ('.features.w0[', '.features.w1[', '.hw[')))]
    weight_history = []
    for path in checkpoints:
        row = avg_demo_presentation_load(path)
        values = {role: math.sqrt(sum((((signed(row['state'][p]) - signed(initial[p])) / qscale) ** 2 for p in weight_paths if p.startswith(f'dut.{role}.')))) for role in ('actor', 'critic')}
        weight_history.append({'step': row['step'], **values})
    (output / 'weight_changes.json').write_text(json.dumps(weight_history, indent=2) + '\n')
    (fig, ax) = plt.subplots(figsize=(8, 3.5), constrained_layout=True)
    for role in ('actor', 'critic'):
        ax.plot([0] + [r['step'] for r in weight_history], [0] + [r[role] for r in weight_history], 'o-', label=role)
    ax.set(xlabel='RTL online updates', ylabel='Weight change from initialization (L2)', title=f'Neuron-owned weights changed during learning: seed {seed}')
    ax.legend()
    ax.grid(alpha=0.15)
    fig.savefig(output / 'weight_changes.png', dpi=180)
    plt.close(fig)
    font_path = Path('/System/Library/Fonts/Supplemental/Arial.ttf')

    def font(size):
        return ImageFont.truetype(str(font_path), size) if font_path.exists() else ImageFont.load_default()
    frames = []
    for tick in range(0, 200, 2):
        im = Image.new('RGB', (900, 470), '#f5f7fb')
        draw = ImageDraw.Draw(im)
        draw.text((25, 15), '15-neuron AVG learner — live clocked RTL simulation', font=font(24), fill='#172b4d')
        draw.text((25, 48), f'Upright balancing | training seed {seed} | evaluation reset {first_episode}', font=font(17), fill='#46566f')
        for (col, (trace, title, color)) in enumerate([(a, 'Before learning', '#7b8796'), (b, f"After {results['updates']:,} RTL updates", '#1769aa')]):
            row = trace[min(tick, len(trace) - 1)]
            raw = row['next_observation'] if tick >= len(trace) else row['observation']
            theta = math.atan2(raw[1], raw[0])
            cx = 225 + 450 * col
            cy = 260
            length = 125
            tip = (cx + length * math.sin(theta), cy - length * math.cos(theta))
            draw.text((35 + 450 * col, 95), title, font=font(20), fill=color)
            draw.line([(cx - 145, cy), (cx + 145, cy)], fill='#d0d8e3', width=2)
            draw.line([(cx, cy + 140), (cx, cy - 145)], fill='#d0d8e3', width=2)
            draw.line([(cx, cy), tip], fill=color, width=9)
            draw.ellipse((tip[0] - 12, tip[1] - 12, tip[0] + 12, tip[1] + 12), fill=color)
            draw.ellipse((cx - 6, cy - 6, cx + 6, cy + 6), fill='#172b4d')
            ended = tick >= len(trace)
            label = f'Fell after {len(trace)} steps' if ended else f"Step {tick + 1}/200 | torque {2 * row['action']:+.2f}"
            draw.text((35 + 450 * col, 420), label, font=font(18), fill='#9b2929' if ended else '#172b4d')
        frames.append(im)
    frames[0].save(output / 'before_after.gif', save_all=True, append_images=frames[1:], duration=100, loop=0, optimize=True)

    def data_image(path):
        return 'data:image/png;base64,' + base64.b64encode(path.read_bytes()).decode()
    passed = 'PASS' if hw['passed'] else 'NOT PASSED'
    count = sum((r['final_mean'] >= 150 for r in hw['seeds']))
    score_summary = f"{count} of {len(hw['seeds'])} seeds reached a final mean return of at least 150; aggregate final mean {hw['mean_final_return']:.2f}."
    failure = '' if hw['failure'] is None else '<p>Run failure: ' + html.escape(json.dumps(hw['failure'])) + '</p>'
    rows = ''.join((f"<tr><td>{r['seed']}</td><td>{r['initial_mean']:.2f}</td><td>{r['final_mean']:.2f}</td><td>{r['exact_checks']:,}</td></tr>" for r in hw['seeds']))
    page = '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">\n<title>Tiny AVG hardware learning demonstration</title><style>\nbody{font:17px system-ui,sans-serif;color:#172b4d;background:#f5f7fb;max-width:1080px;margin:30px auto;padding:0 22px;line-height:1.55}\nh1{line-height:1.15}section{background:white;padding:22px;margin:20px 0;border-radius:12px}img,canvas{width:100%;height:auto}table{border-collapse:collapse;width:100%}td,th{text-align:left;padding:10px;border-bottom:1px solid #ddd}button{padding:10px 18px;cursor:pointer}input{width:65%}.note{color:#536176;font-size:15px}code{font-size:14px}</style>\n<h1>A tiny AVG learner controls an upright pendulum</h1>\n<p>15 neuron tiles · 63 weights and biases · both networks learn inside clocked RTL simulation</p>\n<section><h2>What was demonstrated</h2><p>Hardware-generated actions drive the simulated pendulum. Observations and rewards return to the hardware, which calculates its own actor and critic updates. No trained software weights or teacher gradients are supplied.</p>\n<p><b>Declared multi-seed behavioral gate: STATUS</b></p><p>SCORE_SUMMARY</p>FAILURE\n<table><thead><tr><th>Training seed</th><th>Frozen initial return</th><th>Final learned return</th><th>Exact numeric checks</th></tr></thead><tbody>ROWS</tbody></table></section>\n<section><h2>Before and after, using recorded RTL evaluation trajectories</h2>\n<label>Recorded checkpoint: <select id="checkpoint"></select></label>\n<canvas id="view" width="900" height="440"></canvas><button id="play">Pause</button> <input id="seek" type="range" min="0" max="199" value="0"><span id="time"></span>\n<p class="note">First predeclared training seed and first evaluation reset. A fallen baseline remains at its last recorded state. Each evaluation uses zero sampling noise and preserves weights, optimizer state, and TD statistics.</p></section>\n<section><h2>Learning curves, including intermediate failures</h2><img src="CURVE" alt="Learning curves across every declared checkpoint"><img src="BARS" alt="Initial and final performance"><img src="WEIGHTS" alt="Changes in actor and critic weights"></section>\n<section><h2>Scope and limits</h2><p>This is an explicit upright-balancing variant, not the standard Pendulum swing-up benchmark. Initial angle and velocity are sampled in [−0.1, 0.1]; episodes terminate beyond 0.5 radians and have a 200-step horizon. Reward is −5 on falling, otherwise 1 − angle² − 0.05 velocity² − 0.001 torque². Learning uses 0.1 times that reward; evaluation reports the raw reward. Standard swing-up development runs did not meet their threshold.</p>\n<p>Scores describe the final declared checkpoint. Development runs also showed deterioration during continued learning. This is not evidence of indefinite training stability. The implementation runs in Verilator, not on an FPGA or fabricated chip; area, power, and hardware frequency remain unmeasured.</p>\n<p class="note">All plots and trajectory data are embedded in this file. Raw protocols, transitions, source snapshots, weight/optimizer state checks and hashes accompany the experiment directories.</p></section>\n<script>const traces=TRACES,checkpoints=CHECKPOINTS;let playing=true,tick=0;const canvas=document.getElementById(\'view\'),ctx=canvas.getContext(\'2d\');\nfunction draw(){ctx.fillStyle=\'#fff\';ctx.fillRect(0,0,900,440);[[\'initial\',\'Before learning\',\'#7b8796\'],[\'trained\',\'After learning\',\'#1769aa\']].forEach(([key,label,color],col)=>{const data=traces[key],r=data[Math.min(tick,data.length-1)],raw=tick>=data.length?r.next_observation:r.observation,theta=Math.atan2(raw[1],raw[0]),x=225+450*col,y=235,len=130;ctx.fillStyle=color;ctx.font=\'22px system-ui\';ctx.fillText(label,50+450*col,45);ctx.strokeStyle=\'#d0d8e3\';ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(x-155,y);ctx.lineTo(x+155,y);ctx.moveTo(x,y-150);ctx.lineTo(x,y+150);ctx.stroke();ctx.strokeStyle=color;ctx.lineWidth=9;ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(x+len*Math.sin(theta),y-len*Math.cos(theta));ctx.stroke();ctx.fillStyle=color;ctx.beginPath();ctx.arc(x+len*Math.sin(theta),y-len*Math.cos(theta),12,0,2*Math.PI);ctx.fill();ctx.font=\'17px system-ui\';ctx.fillText(tick>=data.length?\'Fell after \'+data.length+\' steps\':\'Torque \'+(2*r.action).toFixed(2),50+450*col,410)});document.getElementById(\'seek\').value=tick;document.getElementById(\'time\').textContent=(tick*.05).toFixed(2)+\' s\'}\nconst selector=document.getElementById(\'checkpoint\');Object.keys(checkpoints).sort((a,b)=>Number(a)-Number(b)).forEach(key=>{const option=document.createElement(\'option\');option.value=key;option.textContent=Number(key).toLocaleString()+\' updates\';selector.appendChild(option)});selector.value=Object.keys(checkpoints).sort((a,b)=>Number(b)-Number(a))[0];selector.onchange=()=>{traces.trained=checkpoints[selector.value];tick=0;draw()};\ndocument.getElementById(\'play\').onclick=()=>{playing=!playing;document.getElementById(\'play\').textContent=playing?\'Pause\':\'Play\'};document.getElementById(\'seek\').oninput=e=>{tick=Number(e.target.value);draw()};setInterval(()=>{if(playing){tick=(tick+1)%200;draw()}},50);draw();</script></html>'
    for (old, new) in {'STATUS': passed, 'SCORE_SUMMARY': score_summary, 'FAILURE': failure, 'ROWS': rows, 'CURVE': data_image(output / 'learning_curves.png'), 'BARS': data_image(output / 'before_after.png'), 'WEIGHTS': data_image(output / 'weight_changes.png'), 'TRACES': json.dumps(traces), 'CHECKPOINTS': json.dumps(evaluation_traces)}.items():
        page = page.replace(old, new)
    (output / 'demo.html').write_text(page)
    manifest = {'schema': 'avg-demo-presentation-v1', 'software_audit': str(software / 'audit.json'), 'rtl_audit': str(rtl / 'audit.json'), 'software_audit_sha256': hashlib.sha256((software / 'audit.json').read_bytes()).hexdigest(), 'rtl_audit_sha256': hashlib.sha256((rtl / 'audit.json').read_bytes()).hexdigest(), 'generator_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), 'first_predeclared_training_seed': seed, 'first_predeclared_evaluation_seed': first_episode, 'hashes': {str(p.relative_to(output)): hashlib.sha256(p.read_bytes()).hexdigest() for p in output.iterdir() if p.is_file() and p.name != 'manifest.json'}}
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return output

def avg_demo_presentation_cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--software', type=Path, required=True)
    p.add_argument('--rtl', type=Path, required=True)
    p.add_argument('--output', type=Path, default=ROOT / 'runs/avg_balance_presentation')
    a = p.parse_args()
    print(avg_demo_presentation_presentation(a.software, a.rtl, a.output))

def test_avg_action_bridge_setup():
    torch.manual_seed(17)
    a = AVG(AVGConfig(obs_dim=3, action_dim=2, hidden_units=3))
    actor = {k: v.detach().double().clone().requires_grad_() for (k, v) in a.actor.state_dict().items()}
    critic = {k: v.detach().double().clone() for (k, v) in a.critic.state_dict().items()}
    return (actor, critic)

class test_avg_action_bridge_ActionBridgeTests(unittest.TestCase):

    def test_exp_and_tanh_grid_and_symmetry(self):
        q = avg_tile_bridge_Fixed()
        m = avg_action_bridge_ActionMath(q)
        for x in np.linspace(-32, 1, 1001):
            self.assertLess(abs(q.decode(m.exp(q.encode(x))) - math.exp(x)), 1e-10)
        for x in np.linspace(0, 20, 1001):
            v = q.encode(x)
            self.assertEqual(m.tanh(-v), -m.tanh(v))
            self.assertLess(abs(q.decode(m.tanh(v)) - math.tanh(x)), 1e-10)
        self.assertEqual(m.tanh(0), 0)
        with self.assertRaises(ValueError):
            m.exp(q.encode(2))

    def test_log_variance_half_factor_and_saved_noise(self):
        q = avg_tile_bridge_Fixed()
        m = avg_action_bridge_SampleModel(q)
        m.forward([q.encode(0.2), q.encode(-2.0)], [q.encode(0.7)])
        m.backward([q.encode(0.4)])
        s = math.exp(-1.0)
        z = 0.2 + s * 0.7
        a = math.tanh(z)
        gz = 0.4 * (1 - a * a)
        self.assertAlmostEqual(q.decode(m.action[0]), a, places=10)
        self.assertAlmostEqual(q.decode(m.head_error[0]), gz, places=10)
        self.assertAlmostEqual(q.decode(m.head_error[1]), gz * 0.5 * s * 0.7, places=10)
        with self.assertRaises(ValueError):
            m.backward([1])

    def test_zero_noise_and_saturated_actions(self):
        q = avg_tile_bridge_Fixed()
        m = avg_action_bridge_SampleModel(q)
        m.forward([q.encode(20.0), q.encode(-20.0), 0, 0], [0, 0])
        m.backward([q.one, q.one])
        self.assertEqual(m.action, [q.one, -q.one])
        self.assertEqual(m.head_error, [0] * 4)
        m.forward([q.encode(0.4), q.encode(2.0)], [0])
        m.backward([q.one])
        self.assertEqual(m.head_error[1], 0)

    def test_critic_input_and_all_actor_gradients_match_autograd(self):
        (actor, critic) = test_avg_action_bridge_setup()
        q = avg_tile_bridge_Fixed()
        m = avg_action_bridge_ConnectedModel(actor, critic, q, 3, 2)
        x = torch.tensor([0.3, -0.4, 0.2], dtype=torch.float64)
        noise = torch.tensor([0.7, -0.2], dtype=torch.float64)
        (loss, trace) = avg_action_bridge_float_action_graph(actor, critic, x, noise)
        grads = torch.autograd.grad(loss, [*actor.values(), trace['critic_input']])
        m.forward(x, noise)
        m.propagate()
        m.learn()
        torch.testing.assert_close(torch.tensor([q.decode(v) for v in m.critic_input_error], dtype=torch.float64), grads[-1], atol=1e-08, rtol=1e-06)
        for ((k, value), expected) in zip(m.actor.tensors('g').items(), grads[:-1]):
            torch.testing.assert_close(value, expected, atol=1e-08, rtol=1e-06, msg=k)

    def test_directional_actor_derivative_with_identical_noise(self):
        (actor, critic) = test_avg_action_bridge_setup()
        q = avg_tile_bridge_Fixed()
        m = avg_action_bridge_ConnectedModel(actor, critic, q, 3, 2)
        x = torch.tensor([0.3, -0.4, 0.2], dtype=torch.float64)
        noise = torch.tensor([0.7, -0.2], dtype=torch.float64)
        m.forward(x, noise)
        m.propagate()
        m.learn()
        generator = torch.Generator().manual_seed(23)
        direction = {k: torch.randn(v.shape, dtype=torch.float64, generator=generator) for (k, v) in actor.items()}
        eps = 1e-06
        plus = {k: v + eps * direction[k] for (k, v) in actor.items()}
        minus = {k: v - eps * direction[k] for (k, v) in actor.items()}
        numeric = (avg_action_bridge_float_action_graph(plus, critic, x, noise)[0] - avg_action_bridge_float_action_graph(minus, critic, x, noise)[0]) / (2 * eps)
        analytic = sum(((g * direction[k]).sum() for (k, g) in m.actor.tensors('g').items()))
        torch.testing.assert_close(analytic, numeric, atol=1e-07, rtol=1e-05)

    def test_critic_nonzero_adaptive_state_is_preserved(self):
        (actor, critic) = test_avg_action_bridge_setup()
        m = avg_action_bridge_ConnectedModel(actor, critic, avg_tile_bridge_Fixed(), 3, 2)
        m.critic.forward([0.1, 0.2, 0.3, 0.4, 0.5])
        m.critic.propagate([0.3])
        m.critic.learn()
        saved = copy.deepcopy((m.critic.w, m.critic.m, m.critic.v, m.critic.g, m.critic.bp, m.critic.features.w, m.critic.features.m, m.critic.features.v, m.critic.features.g, m.critic.features.bp))
        m.forward([0.3, -0.4, 0.2], [0.7, -0.2])
        m.propagate()
        m.learn()
        self.assertEqual(saved, (m.critic.w, m.critic.m, m.critic.v, m.critic.g, m.critic.bp, m.critic.features.w, m.critic.features.m, m.critic.features.v, m.critic.features.g, m.critic.features.bp))

    def test_candidate_has_no_autograd_and_requires_fresh_context(self):
        (actor, critic) = test_avg_action_bridge_setup()
        m = avg_action_bridge_ConnectedModel(actor, critic, avg_tile_bridge_Fixed(), 3, 2)
        with self.assertRaises(ValueError):
            m.propagate()
        with patch('torch.autograd.grad', side_effect=AssertionError('autograd')), patch.object(torch.Tensor, 'backward', side_effect=AssertionError('backward')):
            m.forward([0.3, -0.4, 0.2], [0.7, -0.2])
            m.propagate()
            m.learn()
            with self.assertRaises(ValueError):
                m.learn()

    def test_repeated_reference_gate_and_protected_evidence(self):
        with tempfile.TemporaryDirectory() as d:
            a = avg_action_bridge_run(Path(d), hidden=3, obs=3, actions=2, steps=8, verilate=False)
            self.assertTrue(a['passed'])
            self.assertTrue(all((h['critic_adaptive_state_exact'] for h in a['history'])))
            with self.assertRaises(FileExistsError):
                avg_action_bridge_run(Path(d), verilate=False)

class test_avg_capture_CaptureTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.fixture = avg_capture_capture(7, synthetic=True, terminated=False)

    def test_replay_serialization_and_gradient_boundaries(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'transition.pt'
            torch.save(self.fixture, path)
            loaded = torch.load(path, weights_only=True)
        avg_capture_compare(self.fixture, loaded)
        report = avg_capture_verify(loaded)
        self.assertTrue(report['tracing_preserves_update'])
        trace = loaded['result']['update_trace']
        self.assertFalse(trace['actor_next']['action']['requires_grad'])
        self.assertFalse(trace['next_value']['requires_grad'])
        self.assertFalse(trace['critic_current']['inputs']['requires_grad'])
        self.assertTrue(trace['critic_policy']['inputs']['requires_grad'])
        self.assertIn('gradient', loaded['result']['actor_trace']['mean'])

    def test_terminal_scaler_branch(self):
        fixture = avg_capture_capture(7, synthetic=True, terminated=True)
        avg_capture_verify(fixture)
        state = fixture['result']['after']
        self.assertEqual(state['episode_return'], 0.0)
        self.assertEqual(state['td_scaler']['return_squared']['count'], 1)
        self.assertEqual(state['td_scaler']['discount']['mean'], 0.0)

    def test_replay_with_initialized_optimizer_and_scaler_state(self):
        fixture = copy.deepcopy(self.fixture)
        fixture['before'] = fixture['result']['after']
        fixture['rng_before_action'] = fixture['result']['rng_after_update']
        fixture['result'] = avg_capture_execute(fixture, traced=True)
        avg_capture_verify(fixture)
        for role in ('actor', 'critic'):
            state = fixture['result']['after'][role + '_optimizer']['state']
            self.assertTrue(all((item['step'].item() == 2 for item in state.values())))

    def test_corrupted_gradient_is_rejected(self):
        fixture = copy.deepcopy(self.fixture)
        gradients = fixture['result']['update_trace']['actor_gradients']
        next(iter(gradients.values())).flatten()[0] += 1
        with self.assertRaisesRegex(AssertionError, 'actor_gradients'):
            avg_capture_verify(fixture)

    def test_populated_scalar_state_restore_matches_continuous_updates(self):
        torch.manual_seed(31)
        config = AVGConfig(obs_dim=5, action_dim=2, hidden_units=8)
        agent = AVG(config)
        observation = np.arange(5, dtype=np.float32)
        next_observation = observation + 0.1
        (action, log_prob) = agent.act(observation)
        agent.update(observation, action, next_observation, 0.23, False, log_prob)
        (state, rng) = (avg_capture_snapshot(agent), torch.get_rng_state().clone())
        from dataclasses import asdict
        cloned = avg_capture_restore(asdict(config), state)
        self.assertIs(type(agent.td_scaler.reward.mean), type(cloned.td_scaler.reward.mean))
        torch.set_rng_state(rng)
        (action, log_prob) = agent.act(next_observation)
        agent.update(next_observation, action, observation, -0.75, True, log_prob)
        torch.set_rng_state(rng)
        (action, log_prob) = cloned.act(next_observation)
        cloned.update(next_observation, action, observation, -0.75, True, log_prob)
        avg_capture_compare(avg_capture_snapshot(agent), avg_capture_snapshot(cloned))

class test_avg_demo_launcher_DemoLauncherTests(unittest.TestCase):

    def test_launcher_import_does_not_load_torch_or_numpy(self):
        result = subprocess.run([sys.executable, '-c', "import sys;sys.path.insert(0,'scripts');import openlane_flow as avg_demo_batch;assert 'torch' not in sys.modules;assert 'numpy' not in sys.modules;print('clean launcher')"], cwd=ROOT, capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('clean launcher', result.stdout)

    def test_runtime_loaded_parent_is_rejected_before_starting_workers(self):
        result = subprocess.run([sys.executable, '-c', "import sys;sys.path.insert(0,'scripts');import openlane_flow as avg_demo_batch;sys.modules['torch']=object();\ntry:avg_demo_batch.avg_demo_batch_run('/tmp/avg-must-not-launch')\nexcept RuntimeError as error:assert 'fresh Python process' in str(error)\nelse:raise AssertionError('unsafe parent accepted')"], cwd=ROOT, capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)

class test_avg_graph_GraphTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.fixture = avg_capture_capture(7, synthetic=True, terminated=False)

    def graph(self, fixture=None):
        graph = avg_graph_UpdateGraph(fixture or self.fixture)
        graph.build()
        return graph

    def test_graph_is_topological_and_matches_capture(self):
        graph = self.graph()
        seen = set()
        for node in graph.nodes:
            self.assertTrue(set(node['inputs']).issubset(seen))
            seen.add(node['id'])
        self.assertEqual(len(seen), len(graph.nodes))
        self.assertTrue(all((item['exact'] for item in graph.checks)))
        checks = graph.audit_gradients()
        self.assertEqual(sum(map(len, checks.values())), 14)
        self.assertTrue(all((item['exact'] for values in checks.values() for item in values)))

    def test_gradient_stops_and_parameter_sharing(self):
        graph = self.graph()
        for name in ('critic_action', 'scaler_log_prob', 'next_value', 'actor_next.action', 'critic_next.value'):
            self.assertFalse(graph.values[name].requires_grad)
        action = graph.values['actor_current.action']
        self.assertIsNone(torch.autograd.grad(graph.values['critic_loss'], action, allow_unused=True, retain_graph=True)[0])
        self.assertIsNotNone(torch.autograd.grad(graph.values['policy_loss'], action, retain_graph=True)[0])
        shared = 'critic.features.0.weight'
        self.assertEqual(sum((node['id'] == shared for node in graph.nodes)), 1)
        self.assertEqual(sum((shared in node['inputs'] for node in graph.nodes)), 3)

    def test_terminal_graph_matches_and_zeros_next_value_gradient(self):
        graph = self.graph(avg_capture_capture(9, synthetic=True, terminated=True))
        graph.audit_gradients()
        error = graph.values['td_error']
        expected = graph.fixture['transition']['reward'] - graph.values['critic_current.value']
        self.assertTrue(torch.equal(error, expected))

    def test_corrupted_reference_is_rejected(self):
        fixture = copy.deepcopy(self.fixture)
        fixture['result']['actor_trace']['normalized_features']['value'][0, 0] += 0.1
        with self.assertRaises(AssertionError):
            self.graph(fixture)

def test_avg_head_bridge_params(role='actor'):
    p = {'features.0.weight': torch.tensor([[0.2, -0.1], [0.3, 0.4]], dtype=torch.float64), 'features.0.bias': torch.tensor([0.1, -0.2], dtype=torch.float64), 'features.2.weight': torch.tensor([[0.4, -0.2], [-0.3, 0.1]], dtype=torch.float64), 'features.2.bias': torch.tensor([0.1, 0.2], dtype=torch.float64)}
    for name in ('mean', 'log_std') if role == 'actor' else ('value',):
        p[name + '.weight'] = torch.tensor([[0.5, -0.2]], dtype=torch.float64)
        p[name + '.bias'] = torch.tensor([-0.3], dtype=torch.float64)
    return p

class test_avg_head_bridge_HeadTests(unittest.TestCase):

    def test_all_head_and_feature_gradients_match_autograd(self):
        for (role, seed) in [('actor', [0.2, -0.4]), ('critic', [0.7])]:
            p = {k: v.requires_grad_() for (k, v) in test_avg_head_bridge_params(role).items()}
            x = torch.tensor([0.2, -0.3], dtype=torch.float64)
            (output, _) = avg_head_bridge_float_graph(p, role, x)
            grads = torch.autograd.grad((output * torch.tensor(seed, dtype=torch.float64)).sum(), tuple(p.values()))
            model = avg_head_bridge_NetworkModel(p, role, avg_tile_bridge_Fixed())
            model.forward(x)
            model.propagate(seed)
            model.learn()
            for ((k, g), expected) in zip(model.tensors('g').items(), grads):
                torch.testing.assert_close(g, expected, atol=1e-10, rtol=1e-09, msg=k)

    def test_negative_linear_head_does_not_apply_leaky_relu(self):
        p = test_avg_head_bridge_params('critic')
        p['value.weight'].zero_()
        p['value.bias'].fill_(-0.5)
        model = avg_head_bridge_NetworkModel(p, 'critic', avg_tile_bridge_Fixed())
        model.forward([0.2, -0.3])
        self.assertEqual(model.q.decode(model.output[0]), -0.5)
        model.propagate([1.0])
        model.learn()
        self.assertEqual(model.q.decode(model.g[0][-1]), 1.0)

    def test_clamp_derivative_is_inclusive_at_both_edges(self):
        for (bias, expected) in [(-21.0, 0.0), (-20.0, 0.4), (-19.0, 0.4), (2.0, 0.4), (3.0, 0.0)]:
            p = test_avg_head_bridge_params()
            p['log_std.weight'].zero_()
            p['log_std.bias'].fill_(bias)
            model = avg_head_bridge_NetworkModel(p, 'actor', avg_tile_bridge_Fixed())
            model.forward([0.2, -0.3])
            model.propagate([0.1, 0.4])
            model.learn()
            self.assertAlmostEqual(model.q.decode(model.head_errors[1]), expected, places=12)
            self.assertEqual(model.q.decode(model.output[1]), max(-20.0, min(2.0, bias)))
            self.assertAlmostEqual(model.q.decode(model.g[1][-1]), expected, places=12)

    def test_two_actor_branches_cancel_before_feature_propagation(self):
        p = test_avg_head_bridge_params()
        p['mean.weight'].fill_(0.5)
        p['log_std.weight'].fill_(-0.5)
        p['mean.bias'].zero_()
        p['log_std.bias'].zero_()
        model = avg_head_bridge_NetworkModel(p, 'actor', avg_tile_bridge_Fixed())
        model.forward([0.2, -0.3])
        model.propagate([1.0, 1.0])
        model.learn()
        self.assertEqual(model.features.boundary, [0, 0])
        for (k, v) in model.tensors('g').items():
            if k.startswith('features.'):
                self.assertEqual(torch.count_nonzero(v), 0)
        self.assertEqual(model.g[0][-1], model.q.one)
        self.assertEqual(model.g[1][-1], model.q.one)

    def test_backward_only_preserves_nonzero_optimizer_state(self):
        model = avg_head_bridge_NetworkModel(test_avg_head_bridge_params('critic'), 'critic', avg_tile_bridge_Fixed())
        model.forward([0.2, -0.3])
        model.propagate([0.4])
        model.learn()
        saved = copy.deepcopy((model.w, model.m, model.v, model.g, model.bp, model.features.w, model.features.m, model.features.v, model.features.g, model.features.bp, model.features.updates))
        model.forward([-0.1, 0.5])
        model.propagate([-0.7])
        self.assertEqual(saved, (model.w, model.m, model.v, model.g, model.bp, model.features.w, model.features.m, model.features.v, model.features.g, model.features.bp, model.features.updates))

    def test_candidate_uses_no_autograd_and_enforces_context(self):
        model = avg_head_bridge_NetworkModel(test_avg_head_bridge_params(), 'actor', avg_tile_bridge_Fixed())
        with self.assertRaises(ValueError):
            model.learn()
        with patch('torch.autograd.grad', side_effect=AssertionError('autograd')), patch.object(torch.Tensor, 'backward', side_effect=AssertionError('backward')):
            model.forward([0.2, -0.3])
            model.propagate([0.1, -0.2])
            with self.assertRaises(ValueError):
                model.propagate([0.1, -0.2])
            model.learn()
            with self.assertRaises(ValueError):
                model.learn()

    def test_repeated_complete_network_numeric_gate(self):
        with tempfile.TemporaryDirectory() as d:
            report = avg_head_bridge_run(Path(d), steps=12, verilate=False)
            self.assertTrue(report['passed'])
            self.assertEqual(len(report['history']), 24)
            self.assertEqual(len(report['independent_clamp_cases']), 3)
            self.assertEqual(sum((not h['learn'] for h in report['history'])), 3)
            with self.assertRaises(FileExistsError):
                avg_head_bridge_run(Path(d), verilate=False)

class test_avg_pc_closed_loop_ActionDrivenEnv:

    def __init__(self, invalid=False):
        self.action_space = SimpleNamespace(shape=(2,))
        self.unwrapped = self
        self.data = SimpleNamespace(qpos=np.zeros(3), qvel=np.zeros(3), time=0.0)
        self.obs_rms = SimpleNamespace(mean=np.zeros(3), var=np.ones(3), count=0.0001)
        self.epsilon = 1e-08
        self.actions = []
        self.resets = 0
        self.closed = False
        self.invalid = invalid

    def reset(self, seed=None):
        self.resets += 1
        self.obs_rms.count += 1
        self.data.time = 0.0
        return (np.array([0.2, -0.1, 0.3], dtype=np.float32), {})

    def step(self, action):
        self.actions.append(action.copy())
        observation = np.array([0.1 + action[0], 0.2 + action[1], 0.3 + action.sum()], dtype=np.float32)
        if self.invalid:
            observation[0] = float('nan')
        self.data.qpos = observation.copy()
        self.data.qvel = np.array([*action, 0.0])
        self.data.time += 0.01
        self.obs_rms.count += 1
        count = len(self.actions)
        return (observation, float(action.sum()), count == 2, count == 5, {})

    def close(self):
        self.closed = True

class test_avg_pc_closed_loop_ClosedLoopTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_actions_drive_observations_without_reference_or_autograd(self):
        env = test_avg_pc_closed_loop_ActionDrivenEnv()
        with tempfile.TemporaryDirectory() as directory, patch.object(AVG, 'act', side_effect=AssertionError('reference action called')), patch.object(AVG, 'update', side_effect=AssertionError('reference update called')), patch('torch.autograd.grad', side_effect=AssertionError('autograd called')), patch.object(torch.Tensor, 'backward', side_effect=AssertionError('backward called')):
            report = avg_pc_closed_loop_run(Path(directory), steps=6, smoke_steps=2, checkpoint_every=1, hidden_units=8, env_factory=lambda _: (env, env))
            self.assertTrue(report['passed'], report['failure'])
            self.assertEqual(report['action_update_exact_matches'], 6)
            self.assertEqual(report['completed_episodes'], 2)
            self.assertEqual([stage['steps'] for stage in report['stages']], [2, 6])
            trajectory = np.load(Path(directory) / 'trajectory.npz')
            np.testing.assert_array_equal(trajectory['action'], np.stack(env.actions))
            np.testing.assert_allclose(trajectory['next_observation'][:, 0], 0.1 + trajectory['action'][:, 0], atol=1e-07)
            self.assertTrue(trajectory['terminated'][1])
            self.assertTrue(trajectory['truncated'][4])
            final = torch.load(Path(directory) / 'checkpoint_000006.pt', weights_only=True)
            self.assertEqual(final['updates'], 6)
            self.assertIsNone(final['pending_action'])
            for role in ('actor', 'critic'):
                self.assertTrue(all((item['step'].item() == 6 for item in final['state'][role + '_optimizer']['state'].values())))
            self.assertEqual(final['state']['td_scaler']['reward']['count'], 6)
            self.assertEqual(final['state']['td_scaler']['return_squared']['count'], 1)
            self.assertEqual(env.resets, 3)
            self.assertTrue(env.closed)

    def test_handshake_and_sampler_independence(self):
        torch.manual_seed(21)
        config = asdict(AVGConfig(obs_dim=3, action_dim=2, hidden_units=8))
        initial = avg_capture_snapshot(AVG(AVGConfig(**config)))
        rng = torch.get_rng_state().clone()
        (a, b) = (avg_pc_closed_loop_ClosedLoopLearner(config, initial, rng), avg_pc_closed_loop_ClosedLoopLearner(config, initial, rng))
        observation = np.ones(3, dtype=np.float32)
        with self.assertRaises(RuntimeError):
            a.learn(observation, 0.3, False)
        action_a = a.act(observation)
        torch.randn(100)
        action_b = b.act(observation)
        np.testing.assert_array_equal(action_a, action_b)
        with self.assertRaises(RuntimeError):
            a.act(observation)
        a.learn(observation, 0.3, False)
        b.learn(observation, 0.3, False)
        np.testing.assert_array_equal(a.act(observation), b.act(observation))

    def test_nonfinite_transition_stops_and_keeps_diagnostics(self):
        env = test_avg_pc_closed_loop_ActionDrivenEnv(invalid=True)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            report = avg_pc_closed_loop_run(output, steps=6, smoke_steps=2, hidden_units=8, env_factory=lambda _: (env, env))
            self.assertFalse(report['passed'])
            self.assertEqual(report['steps_completed'], 0)
            self.assertEqual(report['failure']['type'], 'FloatingPointError')
            self.assertTrue((output / 'failure.pt').exists())
            self.assertEqual(report['stages'], [])
            self.assertTrue(env.closed)
            with self.assertRaises(FileExistsError):
                avg_pc_closed_loop_run(output, steps=6, smoke_steps=2, hidden_units=8, env_factory=lambda _: (env, env))

def test_avg_pc_features_small_case():
    generator = torch.Generator().manual_seed(21)

    def rand(*shape):
        return torch.randn(*shape, generator=generator, dtype=torch.float64)
    inputs = rand(1, 3)
    params = {'features.0.weight': rand(4, 3), 'features.0.bias': rand(4), 'features.2.weight': rand(5, 4), 'features.2.bias': rand(5)}
    return (inputs, params, rand(1, 5))

def test_avg_pc_features_oracle(inputs, params, boundary, floor=1e-08):
    value = F.leaky_relu(F.linear(inputs, params['features.0.weight'], params['features.0.bias']), 0.01)
    value = F.leaky_relu(F.linear(value, params['features.2.weight'], params['features.2.bias']), 0.01)
    return (value / value.norm(dim=1, keepdim=True).clamp_min(floor) * boundary).sum()

class test_avg_pc_features_PCFeatureTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def assert_oracle(self, inputs, params, boundary, floor=1e-08):
        leaves = {key: value.clone().requires_grad_() for (key, value) in params.items()}
        expected = torch.autograd.grad(test_avg_pc_features_oracle(inputs, leaves, boundary, floor), tuple(leaves.values()))
        pc = avg_pc_features_FixedPredictionFeatures(inputs, params, boundary, floor=floor)
        for _ in range(8):
            pc.tick(1.0)
        for (key, reference) in zip(leaves, expected):
            torch.testing.assert_close(pc.gradients()[key], reference, rtol=1e-10, atol=1e-10)
        return pc

    def test_gradients_match_independent_autograd_and_finite_difference(self):
        (inputs, params, boundary) = test_avg_pc_features_small_case()
        pc = self.assert_oracle(inputs, params, boundary)
        generator = torch.Generator().manual_seed(9)
        direction = {key: torch.randn(value.shape, generator=generator, dtype=value.dtype) for (key, value) in params.items()}
        step = 1e-06
        plus = {key: value + step * direction[key] for (key, value) in params.items()}
        minus = {key: value - step * direction[key] for (key, value) in params.items()}
        numerical = (test_avg_pc_features_oracle(inputs, plus, boundary) - test_avg_pc_features_oracle(inputs, minus, boundary)) / (2 * step)
        analytical = sum(((pc.gradients()[key] * direction[key]).sum() for key in params))
        torch.testing.assert_close(analytical, numerical, rtol=1e-07, atol=1e-08)

    def test_synchronous_tick_does_not_perform_reverse_sweep(self):
        pc = avg_pc_features_FixedPredictionFeatures(*test_avg_pc_features_small_case())
        pc.tick(1.0)
        for key in ('features_0', 'features_1', 'features_2', 'norm_raw'):
            self.assertEqual(torch.count_nonzero(pc.errors[key]), 0)
        self.assertGreater(torch.count_nonzero(pc.errors['features_3']), 0)

    def test_radial_boundary_cancels_through_normalization_route(self):
        (inputs, params, boundary) = test_avg_pc_features_small_case()
        probe = avg_pc_features_FixedPredictionFeatures(inputs, params, boundary)
        pc = avg_pc_features_FixedPredictionFeatures(inputs, params, probe.predictions['normalized_features'])
        pc.tick(1.0)
        self.assertGreater(float(pc.errors['features_3'].norm()), 0.01)
        for _ in range(7):
            pc.tick(1.0)
        torch.testing.assert_close(pc.errors['features_3'], torch.zeros_like(boundary), atol=1e-12, rtol=0)

    def test_zero_features_and_norm_clamp_boundary(self):
        (inputs, params, boundary) = test_avg_pc_features_small_case()
        floor = 0.001
        for magnitude in (0.0, floor / 2, floor):
            modified = {key: value.clone() for (key, value) in params.items()}
            modified['features.2.weight'].zero_()
            modified['features.2.bias'].zero_()
            modified['features.2.bias'][0] = magnitude
            self.assert_oracle(inputs, modified, boundary, floor)

    def test_pc_runtime_cannot_call_autograd(self):
        (inputs, params, boundary) = test_avg_pc_features_small_case()
        with patch('torch.autograd.grad', side_effect=AssertionError('autograd called')), patch.object(torch.Tensor, 'backward', side_effect=AssertionError('backward called')):
            pc = avg_pc_features_FixedPredictionFeatures(inputs, params, boundary)
            for _ in range(8):
                pc.tick(1.0)
            for value in [*pc.errors.values(), *pc.gradients().values()]:
                self.assertFalse(value.requires_grad)
                self.assertIsNone(value.grad_fn)

    def test_captured_signals_relax_and_short_run_is_not_accepted(self):
        fixture = avg_capture_capture(19, synthetic=True, terminated=False)
        for case in ('actor_current', 'critic_current', 'critic_policy'):
            (report, _) = avg_pc_features_audit_case(fixture, case, 0.5, 64)
            self.assertTrue(report['passed'])
            self.assertGreater(report['first_signal_parity_tick'], 1)
            (report, _) = avg_pc_features_audit_case(fixture, case, 1.0, 1)
            self.assertFalse(report['passed'])

    def test_invalid_step_and_nonfinite_boundary_are_rejected(self):
        pc = avg_pc_features_FixedPredictionFeatures(*test_avg_pc_features_small_case())
        for eta in (0, -0.5, 1.1, float('nan')):
            with self.assertRaises(ValueError):
                pc.tick(eta)
        (inputs, params, boundary) = test_avg_pc_features_small_case()
        boundary[0, 0] = float('nan')
        with self.assertRaises(ValueError):
            avg_pc_features_FixedPredictionFeatures(inputs, params, boundary)

class test_avg_pc_stream_StreamTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_independent_state_and_candidate_uses_no_autograd(self):
        torch.manual_seed(21)
        config = AVGConfig(obs_dim=3, action_dim=2, hidden_units=8)
        reference = AVG(config)
        candidate = avg_pc_stream_PCStreamLearner(asdict(config), avg_capture_snapshot(reference))
        transition = {'observation': torch.ones(3), 'next_observation': torch.zeros(3), 'reward': 0.3, 'terminated': False}
        noise = {'current': torch.randn(1, 2), 'next': torch.randn(1, 2)}
        for role in ('actor', 'critic'):
            for (ref, cand) in zip(getattr(reference, role).parameters(), getattr(candidate.agent, role).parameters()):
                self.assertNotEqual(ref.data_ptr(), cand.data_ptr())
        initial = avg_capture_snapshot(reference)
        with patch('torch.autograd.grad', side_effect=AssertionError('autograd called')), patch.object(torch.Tensor, 'backward', side_effect=AssertionError('backward called')):
            candidate.step(transition, noise)
            candidate.step(transition, noise)
        for role in ('actor', 'critic'):
            for (name, value) in getattr(reference, role).state_dict().items():
                self.assertTrue(torch.equal(value, initial[role][name]))
            state = getattr(candidate.agent, role + '_optimizer').state_dict()['state']
            self.assertTrue(all((item['step'].item() == 2 for item in state.values())))
        self.assertEqual(candidate.agent.td_scaler.reward.count, 2)

    def test_saved_stream_replays_every_comparison_exactly(self):
        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / 'first'
            report = avg_pc_stream_run_stream(first, stages=(12,), synthetic=True, hidden_units=8)
            stream = torch.load(first / 'stream.pt', weights_only=True)
            replay = avg_pc_stream_run_stream(Path(directory) / 'replay', stages=(12,), replay=stream)
            self.assertEqual(report['history'], replay['history'])
            self.assertEqual(report['first_divergence'], replay['first_divergence'])
            self.assertEqual(report['steps_completed'], 12)
            self.assertEqual(report['episodes_ended'], 2)
            self.assertEqual(stream['records'][6]['transition']['terminated'], True)
            self.assertEqual(stream['records'][10]['truncated'], True)

    def test_failed_stage_does_not_extend_or_overwrite_evidence(self):
        original = avg_pc_stream_PCStreamLearner.step

        def broken_step(candidate, transition, noise):
            result = original(candidate, transition, noise)
            with torch.no_grad():
                next(candidate.agent.actor.parameters()).add_(0.1)
            return result
        with tempfile.TemporaryDirectory() as directory, patch.object(avg_pc_stream_PCStreamLearner, 'step', broken_step):
            output = Path(directory)
            report = avg_pc_stream_run_stream(output, stages=(2, 4), synthetic=True, hidden_units=8)
            self.assertFalse(report['passed'])
            self.assertEqual(report['first_divergence']['step'], 1)
            self.assertEqual(report['steps_completed'], 2)
            self.assertEqual(report['stages'], [{'steps': 2, 'passed': False}])
            self.assertTrue((output / 'first_divergence.pt').exists())
            with self.assertRaises(FileExistsError):
                avg_pc_stream_run_stream(output, stages=(2,), synthetic=True, hidden_units=8)

    def test_scalars_compare_in_their_numeric_domain_and_nan_fails(self):
        self.assertTrue(avg_pc_stream_tensor_check('scalar', np.float64(0.123456789), 0.123456789, 0)['passed'])
        self.assertFalse(avg_pc_stream_tensor_check('step', 1, 2, 0, exact=True)['passed'])
        self.assertFalse(avg_pc_stream_tensor_check('nonfinite', torch.tensor(float('nan')), torch.tensor(0.0), 1)['passed'])
        self.assertEqual(avg_pc_stream_PROTOCOL['adam_exp_avg_sq_atol'], 1e-10)

class test_avg_pc_update_PCUpdateTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.fixture = avg_capture_capture(7, synthetic=True, terminated=False)

    def settle(self, inputs, ticks=64):
        pc = avg_pc_update_PCUpdate(inputs)
        for _ in range(ticks):
            pc.tick(1.0)
        return pc

    def test_all_fourteen_gradients_and_insufficient_settling(self):
        for (eta, ticks) in ((0.5, 128), (1.0, 64)):
            (report, _) = avg_pc_update_audit(self.fixture, eta, ticks)
            self.assertTrue(report['passed'])
            self.assertEqual(len(report['gradient_checks']), 14)
            self.assertGreater(report['first_gradient_parity_tick'], 1)
        (report, _) = avg_pc_update_audit(self.fixture, 1.0, 1)
        self.assertFalse(report['passed'])

    def test_small_norm_reference_gradients_and_adam_moments_are_exact(self):
        fixture = copy.deepcopy(self.fixture)
        fixture['transition']['observation'] *= 0.0001
        fixture['result'] = avg_capture_execute(fixture, traced=True)
        learner = avg_pc_stream_PCStreamLearner(fixture['config'], fixture['before'])
        with patch('torch.autograd.grad', side_effect=AssertionError('autograd called')), patch.object(torch.Tensor, 'backward', side_effect=AssertionError('backward called')):
            (pc, _) = learner.step(fixture['transition'], avg_pc_update_candidate_inputs(fixture)['noise'])
        for (role, gradients) in pc.gradients().items():
            for (name, value) in gradients.items():
                self.assertTrue(torch.equal(value, fixture['result']['update_trace'][role + '_gradients'][name]), f'{role}.{name}')
            actual = getattr(learner.agent, role + '_optimizer').state_dict()['state']
            expected = fixture['result']['after'][role + '_optimizer']['state']
            for (key, fields) in actual.items():
                for (field, value) in fields.items():
                    self.assertTrue(torch.equal(value, expected[key][field]), f'{role}.{key}.{field}')

    def test_shared_cholesky_and_synchronous_error_transport(self):
        pc = avg_pc_update_PCUpdate(avg_pc_update_candidate_inputs(self.fixture))
        scale = 'actor_current.scale_tril'
        self.assertEqual(pc.nodes['actor_current.pre_tanh_action']['parents'][1], scale)
        self.assertEqual(pc.nodes['actor_current.whitened']['parents'][0], scale)
        self.assertEqual(pc.nodes['actor_current.diagonal_log']['parents'][0], scale)
        self.assertEqual(pc.nodes['actor_current.correction']['parents'], ['actor_current.pre_tanh_action', 'actor_current.pre_tanh_action'])
        pc.tick(1.0)
        self.assertTrue(all((torch.count_nonzero(value) == 0 for params in pc.gradients().values() for value in params.values())))

    def test_candidate_has_no_access_to_reference_gradients_or_autograd(self):
        reduced = copy.deepcopy(self.fixture)
        reduced['result'] = {'actor_trace': {'standard_normal': self.fixture['result']['actor_trace']['standard_normal']}, 'update_trace': {'actor_next': {'standard_normal': self.fixture['result']['update_trace']['actor_next']['standard_normal']}}}
        del reduced['before']['parameter_gradients']
        inputs = avg_pc_update_candidate_inputs(reduced)
        with patch('torch.autograd.grad', side_effect=AssertionError('autograd called')), patch.object(torch.Tensor, 'backward', side_effect=AssertionError('backward called')):
            pc = self.settle(inputs)
            gradients = pc.gradients()
        self.assertTrue(all((check['passed'] for check in avg_pc_update_check_gradients(pc, self.fixture).values())))
        for role in gradients.values():
            for value in role.values():
                self.assertFalse(value.requires_grad)
                self.assertIsNone(value.grad_fn)

    def test_terminal_and_noninitial_scalar_state(self):
        fixture = avg_capture_capture(13, synthetic=True, terminated=True)
        fixture['before'] = fixture['result']['after']
        fixture['rng_before_action'] = fixture['result']['rng_after_update']
        fixture['transition']['reward'] = -0.75
        fixture['result'] = avg_capture_execute(fixture, traced=True)
        (report, _) = avg_pc_update_audit(fixture, 1.0, 64)
        self.assertTrue(report['passed'])

    def test_clipped_log_variance_and_saturated_action(self):
        fixture = copy.deepcopy(self.fixture)
        p = fixture['before']['actor']
        p['mean.weight'].zero_()
        p['mean.bias'].fill_(12)
        p['log_std.weight'].zero_()
        p['log_std.bias'][:3] = -25
        p['log_std.bias'][3:] = 3
        fixture['result'] = avg_capture_execute(fixture, traced=True)
        (report, state) = avg_pc_update_audit(fixture, 1.0, 64)
        self.assertTrue(report['passed'])
        self.assertEqual(torch.count_nonzero(state['gradients']['actor']['log_std.bias']), 0)

    def test_gradient_stops_exclude_target_and_policy_critic_updates(self):
        pc = self.settle(avg_pc_update_candidate_inputs(self.fixture))
        for name in pc.nodes:
            if name.startswith(('actor_next.', 'critic_next.')) or name in ('td_sigma', 'next_value', 'detached_action'):
                self.assertEqual(torch.count_nonzero(pc.errors[name]), 0)
        self.assertGreater(torch.count_nonzero(pc.errors['critic_policy.inputs']), 0)
        trainable_critic = {name for (name, node) in pc.nodes.items() if node['op'] == 'affine' and node['role'] == 'critic' and node['trainable']}
        self.assertEqual(trainable_critic, {'critic_current.features_0', 'critic_current.features_2', 'critic_current.output'})
        checks = avg_pc_update_check_gradients(pc, self.fixture)
        self.assertTrue(all((check['passed'] for check in checks.values())))

    def test_complete_actor_and_critic_directional_finite_differences(self):
        torch.manual_seed(21)
        agent = AVG(AVGConfig(obs_dim=3, action_dim=2, hidden_units=5))
        before = avg_capture_snapshot(agent)
        inputs = {'config': asdict(agent.config), 'parameters': {role: {key: value.double() for (key, value) in before[role].items()} for role in ('actor', 'critic')}, 'td_scaler': before['td_scaler'], 'episode_return': 0.0, 'transition': {'observation': torch.randn(3, dtype=torch.float64), 'next_observation': torch.randn(3, dtype=torch.float64), 'reward': 0.3, 'terminated': False}, 'noise': {'current': torch.randn(1, 2, dtype=torch.float64), 'next': torch.randn(1, 2, dtype=torch.float64)}}
        pc = self.settle(inputs)
        generator = torch.Generator().manual_seed(8)
        step = 1e-06
        for role in ('actor', 'critic'):
            directions = {key: torch.randn(value.shape, dtype=value.dtype, generator=generator) for (key, value) in inputs['parameters'][role].items()}
            objectives = []
            for sign in (1, -1):
                changed = copy.deepcopy(inputs)
                for key in directions:
                    changed['parameters'][role][key] += sign * step * directions[key]
                evaluation = avg_pc_update_PCUpdate(changed)
                if role == 'actor':
                    objectives.append(evaluation.values['policy_loss'])
                else:
                    (t, c) = (inputs['transition'], inputs['config'])
                    error = t['reward'] + c['gamma'] * pc.values['next_value'] - evaluation.values['critic_current.value']
                    objectives.append((error / pc.values['td_sigma']).square())
            numerical = (objectives[0] - objectives[1]) / (2 * step)
            analytic = sum(((pc.gradients()[role][key] * direction).sum() for (key, direction) in directions.items()))
            torch.testing.assert_close(analytic.reshape_as(numerical), numerical, rtol=1e-07, atol=1e-08)

class test_avg_pendulum_demo_PendulumDemoTests(unittest.TestCase):

    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(7)

    def test_analytic_actor_matches_native_distribution_and_every_gradient(self):
        config = AVGConfig(obs_dim=3, action_dim=1, hidden_units=3)
        original = AVG(config)
        fast = DiagonalActor(3, 1, 3)
        fast.load_state_dict(original.actor.state_dict())
        x = torch.tensor([[0.3, -0.2, 0.4]])
        noise = torch.tensor([[0.7]])

        def sample(dist, sample_shape=torch.Size()):
            return dist.loc + (dist.scale_tril @ noise.unsqueeze(-1)).squeeze(-1)
        with patch.object(MultivariateNormal, 'rsample', sample):
            (a, lp) = original.actor(x)
        (b, blp) = fast(x, noise=noise)
        torch.testing.assert_close(a, b, atol=1e-07, rtol=1e-06)
        torch.testing.assert_close(lp, blp, atol=1e-07, rtol=1e-06)
        ga = torch.autograd.grad(0.03 * lp.sum() + a.square().sum(), tuple(original.actor.parameters()))
        gb = torch.autograd.grad(0.03 * blp.sum() + b.square().sum(), tuple(fast.parameters()))
        for (left, right) in zip(ga, gb):
            torch.testing.assert_close(left, right, atol=1e-06, rtol=1e-05)

    def test_fast_full_update_matches_original_avg(self):
        config = AVGConfig(obs_dim=3, action_dim=1, hidden_units=3, alpha=0.001, actor_lr=0.001, critic_lr=0.007)
        source = AVG(config)
        fast = TinyAVG(config)
        fast.actor.load_state_dict(source.actor.state_dict())
        fast.critic.load_state_dict(source.critic.state_dict())
        x = np.array([0.9, 0.1, 0.01], dtype=np.float32)
        nx = np.array([0.8, 0.2, 0.03], dtype=np.float32)
        rng = torch.get_rng_state().clone()
        (a, lp) = source.act(x)
        source.update(x, a, nx, 0.1, True, lp)
        torch.set_rng_state(rng)
        (b, blp) = fast.act(x)
        fast.update(x, b, nx, 0.1, True, blp)
        torch.testing.assert_close(a, b)
        torch.testing.assert_close(lp, blp)
        for role in ('actor', 'critic'):
            for (p, q) in zip(getattr(source, role).parameters(), getattr(fast, role).parameters()):
                torch.testing.assert_close(p, q, atol=1e-06, rtol=1e-05)
                torch.testing.assert_close(p.grad, q.grad, atol=1e-05, rtol=1e-05)
            so = getattr(source, role + '_optimizer')
            fo = getattr(fast, role + '_optimizer')
            for (p, q) in zip(getattr(source, role).parameters(), getattr(fast, role).parameters()):
                for key in ('exp_avg', 'exp_avg_sq', 'step'):
                    torch.testing.assert_close(so.state[p][key], fo.state[q][key], atol=1e-05, rtol=1e-05)

    def test_balance_variant_is_explicit_and_has_real_failure_termination(self):
        standard = make_pendulum_env('swingup')
        balance = make_pendulum_env('balance')
        try:
            (raw, _) = balance.reset(seed=7)
            self.assertLessEqual(abs(np.arctan2(raw[1], raw[0])), 0.1)
            self.assertLessEqual(abs(raw[2]), 0.1)
            standard.reset(seed=7)
            standard.unwrapped.state = np.array([0.6, 0.0])
            balance.unwrapped.state = np.array([0.6, 0.0])
            (_, _, term, _, _) = standard.step(np.array([0.0], dtype=np.float32))
            self.assertFalse(term)
            (_, reward, term, _, _) = balance.step(np.array([0.0], dtype=np.float32))
            self.assertTrue(term)
            self.assertEqual(reward, -5.0)
            np.testing.assert_array_equal(pendulum_observation([1.0, 0.0, 8.0]), [1.0, 0.0, 1.0])
        finally:
            standard.close()
            balance.close()

    def test_evaluation_preserves_parameters_optimizer_and_sampler_rng(self):
        agent = TinyAVG(AVGConfig(obs_dim=3, action_dim=1, hidden_units=3))
        before = copy.deepcopy(agent.actor.state_dict())
        rng = torch.get_rng_state().clone()
        first = evaluate_pendulum_legacy(agent.actor, [20000, 20001], task='balance')
        second = evaluate_pendulum_legacy(agent.actor, [20000, 20001], task='balance')
        self.assertEqual(first, second)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        for (name, value) in before.items():
            self.assertTrue(torch.equal(value, agent.actor.state_dict()[name]))
        self.assertFalse(agent.actor_optimizer.state)
        self.assertFalse(agent.critic_optimizer.state)

    def test_short_run_cannot_claim_behavior_and_preserves_evidence(self):
        with tempfile.TemporaryDirectory() as d:
            report = run_pendulum_legacy(Path(d), seeds=[7], steps=2, eval_every=2, task='balance')
            self.assertFalse(report['passed'])
            self.assertEqual(report['seeds'][0]['updates'], 2)
            protocol = json.loads((Path(d) / 'protocol.json').read_text())
            for (name, digest) in protocol['archived_source_sha256'].items():
                self.assertEqual(hashlib.sha256((Path(d) / name).read_bytes()).hexdigest(), digest)
            checkpoint = torch.load(Path(d) / 'seed_7/step_2.pt', weights_only=True)
            self.assertEqual(checkpoint['step'], 2)
            with self.assertRaises(FileExistsError):
                run_pendulum_legacy(Path(d), steps=2)

    def test_retention_gate_rejects_a_good_final_score_after_bad_checkpoints(self):
        from openlane_flow import avg_demo_batch_gate_summary as gate_summary
        good = [{'initial_mean': 5.0, 'final_mean': 199.0, 'history': [{'mean': x} for x in (5.0, 180.0, 190.0, 199.0)]} for _ in range(3)]
        self.assertTrue(gate_summary(good, 3, 3)['passed'])
        collapsed = copy.deepcopy(good)
        for row in collapsed:
            row['history'][1]['mean'] = 0.0
        self.assertFalse(gate_summary(collapsed, 3, 3)['passed'])
        self.assertFalse(gate_summary(good[:1], 1, 3)['passed'])
        self.assertFalse(gate_summary(good, 3, 3, [{'error': 'worker incomplete'}])['passed'])

    def test_saved_adam_state_reconstructs_exact_preupdate_weights(self):
        reconstruct = avg_demo_numerics_reconstruct
        bindings = avg_rtl_session_bindings
        config = AVGConfig(obs_dim=3, action_dim=1, hidden_units=3, alpha=0.001, actor_lr=0.001, critic_lr=0.007)
        initial = TinyAVG(config)
        q = avg_tile_bridge_Fixed(40)
        model = avg_transition_bridge_Learner(initial.actor.state_dict(), initial.critic.state_dict(), q)
        avg_rtl_session_set_controls(model, asdict(config))
        for term in (False, True):
            before = {role: getattr(model, role).tensors('w') for role in ('actor', 'critic')}
            model.act([0.95, 0.1, 0.02], [0.7])
            model.update([0.96, 0.11, 0.03], [-0.3], 0.1, term)
            state = {path: f'{value & (1 << 128) - 1:032x}' for (path, value) in bindings(model)}
            for role in ('actor', 'critic'):
                (params, grads) = reconstruct(state, role, asdict(config), q)
                for (name, value) in before[role].items():
                    torch.testing.assert_close(value, params[name].detach(), atol=0, rtol=0)
            self.assertEqual(q.saturations, 0)

    @unittest.skipUnless(os.environ.get('AVG_RTL_BUILD'), 'Set AVG_RTL_BUILD for live simulator regression')
    def test_live_rtl_actions_updates_and_frozen_evaluation(self):
        build = Path(os.environ['AVG_RTL_BUILD'])
        config = json.loads((build / 'manifest.json').read_text())['config']
        agent = TinyAVG(AVGConfig(**config))
        model = avg_transition_bridge_Learner(agent.actor.state_dict(), agent.critic.state_dict(), avg_tile_bridge_Fixed(40))
        avg_rtl_session_set_controls(model, config)
        with avg_rtl_session_RTLSession(build, timeout=15) as session:
            session.configure(model)
            session.check_state(model)
            for i in range(8):
                obs = np.array([0.95, 0.1, 0.02 * i])
                nx = np.array([0.96, 0.11, 0.03 * i])
                noise = 0.7
                nn = -0.3
                term = i == 4
                got = session.act(obs, noise)
                model.act(obs, [noise])
                self.assertEqual(got, [model.action[0], model.log_prob])
                outputs = session.update(nx, nn, 0.1, term)
                model.update(nx, [nn], 0.1, term)
                expected = [model.td_error, model.scaler.sigma, model.policy_loss, model.critic_loss]
                self.assertEqual([int(v, 16) for v in outputs], [v & (1 << (128 if j == 3 else 64)) - 1 for (j, v) in enumerate(expected)])
                session.check_state(model)
            rtl_evaluate = avg_pendulum_rtl_demo_evaluate
            result = rtl_evaluate(session, model, [20000], task='balance')
            self.assertTrue(result['adaptive_state_unchanged'])
            session.check_state(model)

class test_avg_pendulum_demo_NormalizedBaselineTests(unittest.TestCase):

    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(7)

    def test_copied_normalizer_matches_wrapper_and_does_not_follow_updates(self):
        env = NormalizeObservation(make_pendulum_env('balance'))
        try:
            env.reset(seed=7)
            for _ in range(5):
                (obs, _, _, _, _) = env.step(np.array([0.2], dtype=np.float32))
            stats = pendulum_rms_state(env)
            raw = env.unwrapped._get_obs()
            np.testing.assert_allclose(normalize_pendulum(raw, stats), obs, rtol=1e-06)
            saved = copy.deepcopy(stats)
            env.step(np.array([1.0], dtype=np.float32))
            for key in stats:
                np.testing.assert_array_equal(stats[key], saved[key])
            self.assertGreater(pendulum_rms_state(env)['count'], stats['count'])
        finally:
            env.close()

    def test_evaluation_is_repeatable_and_preserves_training_state(self):
        env = NormalizeObservation(make_pendulum_env('balance'))
        try:
            env.reset(seed=7)
            agent = TinyAVG(AVGConfig(obs_dim=3, action_dim=1, hidden_units=8))
            stats = pendulum_rms_state(env)
            before = copy.deepcopy(agent.actor.state_dict())
            rng = torch.get_rng_state().clone()
            first = evaluate_pendulum(agent.actor, stats, [40000, 40001], task='balance')
            self.assertEqual(first, evaluate_pendulum(agent.actor, stats, [40000, 40001], task='balance'))
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            for (key, value) in before.items():
                self.assertTrue(torch.equal(value, agent.actor.state_dict()[key]))
            for key in stats:
                np.testing.assert_array_equal(stats[key], pendulum_rms_state(env)[key])
            self.assertFalse(agent.actor_optimizer.state)
        finally:
            env.close()

    def test_gate_requires_retention_and_fresh_evaluations(self):
        history = [{'step': step, 'evaluation': {'mean': score}} for (step, score) in [(0, 5), (10000, 195), (20000, 196), (30000, 197)]]
        self.assertTrue(pendulum_seed_gate(history, {'mean': 198}, 'balance'))
        self.assertFalse(pendulum_seed_gate(history, {'mean': 100}, 'balance'))
        history[1]['evaluation']['mean'] = 10
        self.assertFalse(pendulum_seed_gate(history, {'mean': 198}, 'balance'))
        self.assertFalse(pendulum_seed_gate(history[-2:], {'mean': 198}, 'balance'))

    def test_short_run_saves_normalizer_but_cannot_claim_robustness(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = run_pendulum(tmp, seeds=[7], steps=2, eval_every=1, hidden=8, eval_episodes=1, fresh_episodes=1, task='balance', lr_decay=0.5, lr_decay_every=1)
            self.assertTrue(report['integration_passed'])
            self.assertFalse(report['passed'])
            saved = torch.load(Path(tmp) / 'seed_7/step_2.pt', weights_only=True)
            self.assertGreater(float(saved['normalization']['count']), 2)
            self.assertEqual(saved['actor_optimizer']['param_groups'][0]['lr'], 0.5 * saved['config']['actor_lr'])
            self.assertEqual(saved['critic_optimizer']['param_groups'][0]['lr'], 0.5 * saved['config']['critic_lr'])
            protocol = json.loads((Path(tmp) / 'protocol.json').read_text())
            self.assertEqual(protocol['gate']['minimum_seeds'], 5)
            with self.assertRaises(FileExistsError):
                run_pendulum(tmp, steps=2)

    def test_deployment_requires_consecutive_full_episodes_not_just_a_high_mean(self):
        history = [{'step': i * 2000, 'evaluation': {'mean': 190.0, 'lengths': [200, 200]}} for i in (1, 2, 3)]
        self.assertTrue(pendulum_deployment_gate(history))
        history[1]['evaluation']['lengths'] = [200, 199]
        self.assertFalse(pendulum_deployment_gate(history))
        self.assertFalse(pendulum_deployment_gate(history[-2:]))
        history[1]['evaluation']['lengths'] = [200, 200]
        history[1]['evaluation']['terminations'] = [False, True]
        self.assertFalse(pendulum_deployment_gate(history))

def test_avg_tile_bridge_parameters():
    return {'features.0.weight': torch.tensor([[0.2, -0.1], [0.3, 0.4]], dtype=torch.float64), 'features.0.bias': torch.tensor([0.1, -0.2], dtype=torch.float64), 'features.2.weight': torch.tensor([[0.4, -0.2], [-0.3, 0.1]], dtype=torch.float64), 'features.2.bias': torch.tensor([0.1, 0.2], dtype=torch.float64)}

class test_avg_tile_bridge_TileBridgeTests(unittest.TestCase):

    def test_signed_rounding_division_saturation_and_overflow(self):
        q = avg_tile_bridge_Fixed(32)
        half = q.one // 2
        self.assertEqual(q.rounded(half), 1)
        self.assertEqual(q.rounded(-half), -1)
        self.assertEqual(q.div(-1, 3), -(q.one // 3))
        self.assertEqual(q.sat(1 << 70), (1 << 63) - 1)
        self.assertEqual(q.saturations, 1)
        with self.assertRaises(ZeroDivisionError):
            q.div(1, 0)
        with self.assertRaises(OverflowError):
            q.rounded(1 << 127)

    def test_unrepresentable_epsilon_is_rejected(self):
        with self.assertRaises(ValueError):
            avg_tile_bridge_FeatureModel(test_avg_tile_bridge_parameters(), avg_tile_bridge_Fixed(16), 1.1e-05)

    def test_tiny_gradient_keeps_second_moment_and_bounded_adam_update(self):
        q = avg_tile_bridge_Fixed()
        model = avg_tile_bridge_FeatureModel(test_avg_tile_bridge_parameters(), q, 1.1e-05)
        model.forward([0.2, -0.3], [0.0, 0.0])
        model.ez = [[q.encode(1e-08)] * 2 for _ in range(2)]
        old = model.w[0][0][-1]
        model.learn()
        self.assertGreater(model.v[0][0][-1], 0)
        change = q.decode(old - model.w[0][0][-1])
        self.assertGreater(change, 0)
        self.assertLessEqual(change, 1.1e-05)

    def test_error_propagation_uses_old_bank(self):
        model = avg_tile_bridge_FeatureModel(test_avg_tile_bridge_parameters(), avg_tile_bridge_Fixed(), 1.1e-05)
        model.forward([0.2, -0.3], [0.1, -0.2])
        model.tick()
        self.assertTrue(any(model.eh[1]))
        self.assertEqual(model.ez, [[0, 0], [0, 0]])
        self.assertEqual(model.eh[0], [0, 0])

    def test_zero_norm_has_no_division_by_zero(self):
        p = {k: torch.zeros_like(v) for (k, v) in test_avg_tile_bridge_parameters().items()}
        model = avg_tile_bridge_FeatureModel(p, avg_tile_bridge_Fixed(), 1.1e-05)
        model.forward([0.0, 0.0], [1e-08, -1e-08])
        self.assertEqual(model.norm, 0)
        self.assertEqual(model.y, [0, 0])
        for _ in range(8):
            model.tick()
        self.assertEqual(model.en, 0)
        model.learn()
        self.assertEqual(model.q.saturations, 0)

    def test_repeated_two_role_float_comparison_and_evidence_protection(self):
        with tempfile.TemporaryDirectory() as d:
            report = avg_tile_bridge_run(Path(d), hidden=3, obs=3, action=2, updates=12, verilate=False)
            self.assertTrue(report['passed'])
            self.assertEqual(report['neuron_tiles'], 12)
            self.assertEqual(report['rtl']['status'], 'not_run')
            self.assertEqual(len(report['history']), 24)
            with self.assertRaises(FileExistsError):
                avg_tile_bridge_run(Path(d), verilate=False)

def test_avg_transition_bridge_initial(seed=7):
    torch.manual_seed(seed)
    a = AVG(AVGConfig(obs_dim=3, action_dim=2, hidden_units=3))
    return (a, a.actor.state_dict(), a.critic.state_dict())

class test_avg_transition_bridge_TransitionTests(unittest.TestCase):

    def test_float32_statistics_sample_rounding_including_ties(self):
        q = avg_tile_bridge_Fixed(40)
        for x in (0.0, -1.0, 0.99, 0.0001, 9999.123, 2 ** 20 + 0.25, 2 ** 20 + 0.1875, -2 ** 20 - 0.1875):
            raw = q.encode(x)
            self.assertEqual(avg_transition_bridge_sample32(raw) / q.one, float(np.float32(raw / q.one)))

    def test_scaler_matches_original_and_terminal_sigma_floor(self):
        q = avg_tile_bridge_Fixed(40)
        s = avg_transition_bridge_Scaler(q)
        r = TDErrorScaler()
        er = 0.0
        for (i, (reward, lp, term)) in enumerate([(1.0, 0.0, False), (1.0, 0.0, False), (1.0, 0.0, True), (-0.2, -2.0, False), (2.0, 1.0, True)]):
            s.update(q.encode(reward), q.encode(lp), q.encode(0.3), q.encode(0.99), term)
            adjusted = reward - 0.3 * lp
            er += adjusted
            r.update(adjusted, 0.0 if term else 0.99, er if term else None)
            if term:
                er = 0.0
            self.assertAlmostEqual(s.sigma / q.one, r.sigma, places=7)
            self.assertEqual(s.count, [r.reward.count, r.discount.count, r.return_squared.count])
        first = avg_transition_bridge_Scaler(q)
        first.update(q.encode(1.0), 0, q.encode(0.3), q.encode(0.99), True)
        self.assertAlmostEqual(first.sigma / q.one, 0.01, places=7)

    def test_log_probability_and_entropy_gradients_match_native_distribution(self):
        (_, p, _) = test_avg_transition_bridge_initial()
        params = {k: v.double().clone().requires_grad_() for (k, v) in p.items()}
        x = torch.tensor([0.2, -0.3, 0.4], dtype=torch.float64)
        noise = torch.tensor([0.7, -1.2], dtype=torch.float64)
        float_graph = avg_head_bridge_float_graph
        (heads, _) = float_graph(params, 'actor', x)
        (mean, lv) = (heads[:2], heads[2:])
        dist = MultivariateNormal(mean, covariance_matrix=torch.diag(lv.exp()))
        z = mean + dist.scale_tril @ noise
        native = dist.log_prob(z) - (2 * (math.log(2) - z - torch.nn.functional.softplus(-2 * z))).sum()
        (_, actual) = avg_transition_bridge_float_sample(params, x, noise)
        torch.testing.assert_close(actual, native, atol=1e-12, rtol=1e-12)
        g1 = torch.autograd.grad(actual, tuple(params.values()), retain_graph=True)
        g2 = torch.autograd.grad(native, tuple(params.values()))
        for (a, b) in zip(g1, g2):
            torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-09)

    def test_first_update_matches_original_float32_avg(self):
        (source, actor, critic) = test_avg_transition_bridge_initial()
        model = avg_transition_bridge_Learner(actor, critic, avg_tile_bridge_Fixed(40))
        x = np.array([0.2, -0.3, 0.4], dtype=np.float32)
        nx = np.array([-0.1, 0.5, 0.2], dtype=np.float32)
        noises = [np.array([0.7, -1.2], dtype=np.float32), np.array([-0.4, 0.3], dtype=np.float32)]
        calls = []

        def sample(distribution, sample_shape=torch.Size()):
            eps = torch.tensor(noises[len(calls)]).reshape(1, -1)
            calls.append(1)
            return distribution.loc + (distribution.scale_tril @ eps.unsqueeze(-1)).squeeze(-1)
        with patch.object(MultivariateNormal, 'rsample', sample):
            (action, lp) = source.act(x)
            source.update(x, action, nx, 0.8, False, lp)
        model.act(x, noises[0])
        model.update(nx, noises[1], 0.8, False)
        self.assertEqual(len(calls), 2)
        for role in ('actor', 'critic'):
            for (key, value) in getattr(model, role).tensors().items():
                torch.testing.assert_close(value, getattr(source, role).state_dict()[key].double(), atol=1e-06, rtol=1e-05)
            for (key, value) in getattr(model, role).tensors('g').items():
                expected = dict(getattr(source, role).named_parameters())[key].grad.double()
                torch.testing.assert_close(value, expected, atol=1e-06, rtol=1e-05)

    def test_termination_stops_target_bootstrap_and_updates_both_networks(self):
        (_, a, c) = test_avg_transition_bridge_initial()
        q = avg_tile_bridge_Fixed(40)
        m = avg_transition_bridge_Learner(a, c, q)
        m.act([0.2, -0.3, 0.4], [0.7, -1.2])
        m.update([-0.1, 0.5, 0.2], [-0.4, 0.3], 0.8, True)
        self.assertEqual(m.target, q.encode(0.8))
        self.assertEqual(m.scaler.episode_return, 0)
        self.assertEqual(m.actor.features.updates, 1)
        self.assertEqual(m.critic.features.updates, 1)
        self.assertEqual(m.scaler.count, [1, 1, 1])

    def test_candidate_never_uses_autograd_and_consumes_context(self):
        (_, a, c) = test_avg_transition_bridge_initial()
        m = avg_transition_bridge_Learner(a, c, avg_tile_bridge_Fixed(40))
        with self.assertRaises(ValueError):
            m.update([0.0, 0.0, 0.0], [0.0, 0.0], 1.0, False)
        with patch('torch.autograd.grad', side_effect=AssertionError('autograd')), patch.object(torch.Tensor, 'backward', side_effect=AssertionError('backward')):
            m.act([0.2, -0.3, 0.4], [0.7, -1.2])
            with self.assertRaises(ValueError):
                m.act([0.2, -0.3, 0.4], [0.7, -1.2])
            m.update([-0.1, 0.5, 0.2], [-0.4, 0.3], 0.8, False)
            with self.assertRaises(ValueError):
                m.update([0.0, 0.0, 0.0], [0.0, 0.0], 1.0, False)

    def test_repeated_full_transition_reference_and_evidence_protection(self):
        with tempfile.TemporaryDirectory() as d:
            a = avg_transition_bridge_run(Path(d), h=2, obs=3, actions=2, steps=32, verilate=False)
            self.assertTrue(a['passed'])
            self.assertTrue(any((h['terminated'] for h in a['history'])))
            self.assertTrue(any((h['truncated'] for h in a['history'])))
            with self.assertRaises(FileExistsError):
                avg_transition_bridge_run(Path(d), verilate=False)


def normalized_pendulum_evaluate(model, stats, seeds, session=None, record=False):
    """Frozen host statistics; RTL owns actions whenever a session is supplied."""
    before = avg_rtl_session_bindings(model)
    rng = torch.get_rng_state().clone()
    if session: session.check_state(model)
    env = make_pendulum_env('balance')
    returns, lengths, terminations, trajectory = [], [], [], []
    try:
        for seed in seeds:
            raw, _ = env.reset(seed=int(seed)); total = 0.
            for step in range(200):
                obs = normalize_pendulum(raw, stats)
                if session: action, lp = session.act(obs, 0., evaluate=True)
                model.actor.forward(obs); model.sample.forward(model.actor.output, [0])
                expected = [model.sample.action[0], model.sample.log_prob]
                if session:
                    if [action, lp] != expected: raise AssertionError('Evaluation RTL action mismatch')
                    session.checks += 2
                else: action = expected[0]
                nxt, reward, term, trunc, _ = env.step(np.array([2*model.q.decode(action)], dtype=np.float32))
                total += float(reward)
                if record: trajectory.append({'episode_seed':int(seed), 'step':step, 'observation':raw.tolist(),
                    'action':model.q.decode(action), 'reward':float(reward), 'next_observation':nxt.tolist(),
                    'terminated':bool(term), 'truncated':bool(trunc)})
                raw = nxt
                if term or trunc: break
            returns.append(total); lengths.append(step+1); terminations.append(bool(term))
        if model.q.saturations or (session and session.q.saturations): raise FloatingPointError('Evaluation saturation')
        if before != avg_rtl_session_bindings(model): raise AssertionError('Evaluation changed adaptive state')
        if not torch.equal(rng, torch.get_rng_state()): raise AssertionError('Evaluation changed training RNG')
        if session: session.check_state(model)
    finally: env.close()
    return {'mean':float(np.mean(returns)), 'std':float(np.std(returns)), 'returns':returns,
            'lengths':lengths, 'terminations':terminations, 'adaptive_state_unchanged':True,
            **({'trajectory':trajectory} if record else {})}


def normalized_pendulum_checkpoint(path, model, env, step, session=None):
    if session: session.check_state(model)
    state = {key:f'{value & ((1<<128)-1):032x}' for key,value in avg_rtl_session_bindings(model)}
    stats = {key:np.asarray(value).tolist() for key,value in pendulum_rms_state(env).items()}
    payload = {'step':step, 'state':state, 'normalization':stats}
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    payload['state_and_normalization_sha256'] = digest
    path.write_text(json.dumps(payload, indent=2)+'\n')
    return digest


def normalized_pendulum_run(output, *, backend='integer', reference_protocol=None, seeds=None,
                            build_dir=None, max_steps=None, state_every=100):
    from contextlib import nullcontext
    reference_protocol = Path(reference_protocol or ROOT/'runs/avg_balance_normalized_h8_deployment_confirmed/protocol.json').resolve()
    reference = json.loads(reference_protocol.read_text())
    config = reference['config']
    required={'obs_dim':3,'action_dim':1,'hidden_units':8,'actor_lr':.0003,'critic_lr':.001,'alpha':.001,'gamma':.99,'beta1':0.,'beta2':.999,'device':'cpu'}
    if (reference['task']!='balance' or any(config.get(k)!=v for k,v in required.items()) or not reference['deployment']['stop_when_balanced']
        or reference['learning_rate_schedule']['factor']!=1.):
        raise ValueError('Expected the confirmed eight-unit normalized train-and-deploy protocol')
    if backend not in ('integer','rtl'): raise ValueError('Unknown backend')
    if backend=='rtl':
        if build_dir is None: raise ValueError('RTL needs --build-dir')
        manifest = json.loads((Path(build_dir)/'manifest.json').read_text())
        if manifest['config'] != config or manifest['frac'] != 40: raise ValueError('RTL build differs from confirmed protocol')
    selected = list(reference['training_seeds'] if seeds is None else seeds)
    if not selected or len(set(selected))!=len(selected) or not set(selected)<=set(reference['training_seeds']):
        raise ValueError('Use unique training seeds from the reference protocol')
    steps = reference['steps_per_seed'] if max_steps is None else max_steps
    if not 0 < steps <= reference['steps_per_seed'] or state_every<1: raise ValueError('Invalid step budget')
    output = Path(output).resolve(); output.mkdir(parents=True, exist_ok=True)
    if (output/'protocol.json').exists(): raise FileExistsError('Choose a fresh output directory')
    protocol = {**reference, 'schema':'avg-normalized-hardware-pendulum-v1', 'backend':backend,
        'training_seeds':selected, 'steps_per_seed':steps, 'reference_protocol':str(reference_protocol),
        'reference_protocol_sha256':hashlib.sha256(reference_protocol.read_bytes()).hexdigest(),
        'frac':40, 'state_check_every':state_every, 'initialization':'Untrained random weights only; zero adaptive state',
        'host_services':['Gymnasium physics', 'online observation normalization', 'Gaussian noise', 'validation stop decision'],
        'scope':'Autonomous integer-model learning' if backend=='integer' else 'Live RTL owns every action and learning update; integer model only checks'}
    sources=output/'sources'; sources.mkdir()
    for name in ('main_flow.py','avg_replication.py'): shutil.copyfile(ROOT/'scripts'/name,sources/name)
    import inspect
    from gymnasium.envs.classic_control.pendulum import PendulumEnv
    for cls,name in ((PendulumEnv,'gymnasium_pendulum.py'),(NormalizeObservation,'gymnasium_normalize_observation.py')):
        shutil.copyfile(inspect.getfile(cls),sources/name)
    protocol['source_sha256']={str(p.relative_to(output)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources.iterdir()}
    (output/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    torch.set_num_threads(1); start=time.monotonic(); results=[]; failure=None
    try:
        for seed in selected:
            torch.manual_seed(seed); initial=TinyAVG(AVGConfig(**config)); q=avg_tile_bridge_Fixed(40)
            model=avg_transition_bridge_Learner(initial.actor.state_dict(),initial.critic.state_dict(),q)
            avg_rtl_session_set_controls(model,config)
            env=NormalizeObservation(make_pendulum_env('balance')); directory=output/f'seed_{seed}'; directory.mkdir()
            history=[]; digest=hashlib.sha256(); checkpoints={}; completed=0
            try:
                with (avg_rtl_session_RTLSession(build_dir) if backend=='rtl' else nullcontext()) as session:
                    if session: session.configure(model)
                    checkpoints['0']=normalized_pendulum_checkpoint(directory/'initial_state.json',model,env,0,session)
                    baseline=normalized_pendulum_evaluate(model,pendulum_rms_state(env),reference['evaluation_seeds'],session)
                    history.append({'step':0,'evaluation':baseline})
                    print(json.dumps({'backend':backend,'seed':seed,'step':0,'mean':baseline['mean']}),flush=True)
                    obs,_=env.reset(seed=seed)
                    with (directory/'transitions.jsonl').open('w') as log:
                        for step in range(1,steps+1):
                            noise=float(torch.randn(1,1)[0,0]); next_noise=float(torch.randn(1,1)[0,0])
                            if session: action,lp=session.act(obs,noise)
                            else: model.act(obs,[noise]); action,lp=model.action[0],model.log_prob
                            nxt,reward,term,trunc,_=env.step(np.array([2*q.decode(action)],dtype=np.float32))
                            if session:
                                model.act(obs,[noise])
                                if [action,lp]!=[model.action[0],model.log_prob]: raise AssertionError(f'RTL action mismatch at {step}')
                                session.checks+=2
                            actual=session.update(nxt,next_noise,float(reward),term) if session else None
                            model.update(nxt,[next_noise],float(reward),term); completed=step
                            if session:
                                expected=[model.td_error,model.scaler.sigma,model.policy_loss,model.critic_loss]
                                if [int(v,16) for v in actual]!=[v&((1<<(128 if i==3 else 64))-1) for i,v in enumerate(expected)]:
                                    raise AssertionError(f'RTL update mismatch at {step}')
                                session.checks+=4
                                if step<=10 or step%state_every==0: session.check_state(model)
                            if q.saturations or (session and session.q.saturations): raise FloatingPointError('Fixed-point saturation')
                            row=[step,obs.tolist(),noise,action,nxt.tolist(),next_noise,float(reward),bool(term),bool(trunc)]
                            line=json.dumps(row)+'\n'; digest.update(line.encode()); log.write(line)
                            if term or trunc: obs,_=env.reset()
                            else: obs=nxt
                            if step%reference['evaluation_every']==0 or step==steps:
                                checkpoints[str(step)]=normalized_pendulum_checkpoint(directory/f'state_{step}.json',model,env,step,session)
                                evaluation=normalized_pendulum_evaluate(model,pendulum_rms_state(env),reference['evaluation_seeds'],session)
                                history.append({'step':step,'evaluation':evaluation})
                                (directory/'evaluations.json').write_text(json.dumps(history,indent=2)+'\n'); log.flush()
                                print(json.dumps({'backend':backend,'seed':seed,'step':step,'mean':evaluation['mean'],
                                    'exact_checks':session.checks if session else 0,'elapsed_seconds':round(time.monotonic()-start,1)}),flush=True)
                                if pendulum_deployment_gate(history): break
                    final=normalized_pendulum_evaluate(model,pendulum_rms_state(env),reference['fresh_final_evaluation_seeds'],session,record=True)
                    (directory/'fresh_final.json').write_text(json.dumps(final)+'\n')
                    final_digest=normalized_pendulum_checkpoint(directory/'deployed_state.json',model,env,completed,session)
                    checks=session.checks if session else 0
                passed=pendulum_deployment_gate(history) and final['mean']>=180. and all(n==200 for n in final['lengths']) and not any(final['terminations'])
                results.append({'seed':seed,'steps':completed,'passed':passed,'initial':baseline,'final':history[-1]['evaluation'],
                    'fresh_final':{k:v for k,v in final.items() if k!='trajectory'},'history':history,'zero_saturations':True,
                    'trajectory_sha256':digest.hexdigest(),'checkpoint_sha256':checkpoints,'deployed_state_sha256':final_digest,'exact_checks':checks})
            finally: env.close()
    except Exception as error: failure={'type':type(error).__name__,'message':str(error),'traceback':traceback.format_exc()}
    audit={'schema':'avg-normalized-hardware-pendulum-result-v1','backend':backend,
        'passed':failure is None and len(results)>=5 and all(r['passed'] for r in results),
        'integration_passed':failure is None,'failure':failure,'seeds':results,'elapsed_seconds':time.monotonic()-start,
        'mean_fresh_return':float(np.mean([r['fresh_final']['mean'] for r in results])) if results else None,
        'protocol_sha256':hashlib.sha256((output/'protocol.json').read_bytes()).hexdigest()}
    (output/'audit.json').write_text(json.dumps(audit,indent=2)+'\n'); return audit


def normalized_pendulum_cli():
    parser=argparse.ArgumentParser(description='Confirmed normalized eight-unit pendulum protocol in integer model or live RTL')
    parser.add_argument('--output',type=Path,required=True); parser.add_argument('--backend',choices=['integer','rtl'],default='integer')
    parser.add_argument('--reference-protocol',type=Path); parser.add_argument('--build-dir',type=Path)
    parser.add_argument('--seeds',type=int,nargs='+'); parser.add_argument('--max-steps',type=int)
    parser.add_argument('--state-every',type=int,default=100); args=parser.parse_args()
    report=normalized_pendulum_run(**vars(args))
    print(json.dumps({k:v for k,v in report.items() if k!='seeds'},indent=2))
    return 0 if report['passed'] else 1



class test_avg_normalized_hardware_Tests(unittest.TestCase):
    def test_normalized_environment_boundary_and_incomplete_gate(self):
        config=asdict(AVGConfig(obs_dim=3,action_dim=1,hidden_units=8,actor_lr=.0003,critic_lr=.001,alpha=.001))
        reference={'task':'balance','config':config,'deployment':{'stop_when_balanced':True},
            'learning_rate_schedule':{'factor':1.},'training_seeds':[307],'steps_per_seed':40000,
            'evaluation_every':5,'evaluation_seeds':[80000],'fresh_final_evaluation_seeds':[100000]}
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); path=root/'reference.json';path.write_text(json.dumps(reference))
            result=normalized_pendulum_run(root/'run',reference_protocol=path,max_steps=5)
            self.assertTrue(result['integration_passed'],result['failure']);self.assertFalse(result['passed'])
            self.assertEqual(result['seeds'][0]['steps'],5)
            rows=[json.loads(line) for line in (root/'run/seed_307/transitions.jsonl').read_text().splitlines()]
            env=NormalizeObservation(make_pendulum_env('balance'));obs,_=env.reset(seed=307)
            try:
                for row in rows:
                    np.testing.assert_array_equal(obs,row[1])
                    nxt,reward,term,trunc,_=env.step(np.array([2*row[3]/2**40],dtype=np.float32))
                    np.testing.assert_array_equal(nxt,row[4]);self.assertEqual(float(reward),row[6])
                    self.assertEqual((bool(term),bool(trunc)),tuple(row[7:9]))
                    if term or trunc:obs,_=env.reset()
                    else:obs=nxt
                saved=json.loads((root/'run/seed_307/deployed_state.json').read_text())['normalization']
                for key,value in pendulum_rms_state(env).items():np.testing.assert_array_equal(saved[key],value)
            finally:env.close()
            with self.assertRaises(FileExistsError):normalized_pendulum_run(root/'run',reference_protocol=path,max_steps=5)



def normalized_pendulum_replay(directory, config, seeds):
    """Cold-load only deployed actor weights and frozen host normalization."""
    saved=json.loads((Path(directory)/'deployed_state.json').read_text()); state=saved['state']
    initial=TinyAVG(AVGConfig(**config)); q=avg_tile_bridge_Fixed(40)
    model=avg_transition_bridge_Learner(initial.actor.state_dict(),initial.critic.state_dict(),q)
    for role in ('actor','critic'):
        net=getattr(model,role)
        for layer,rows in enumerate(net.features.w):
            for n,row in enumerate(rows):
                for i in range(len(row)):row[i]=avg_demo_numerics_signed(state[f'dut.{role}.features.w{layer}[{n}][{i}]'])
        for n,row in enumerate(net.w):
            for i in range(len(row)):row[i]=avg_demo_numerics_signed(state[f'dut.{role}.hw[{n}][{i}]'])
    stats={key:(np.asarray(value,dtype=np.float32) if key in ('mean','var') else value) for key,value in saved['normalization'].items()}
    return normalized_pendulum_evaluate(model,stats,seeds)


def normalized_pendulum_equivalence(integer, rtl):
    roots=[Path(integer).resolve(),Path(rtl).resolve()]
    audits=[json.loads((p/'audit.json').read_text()) for p in roots]
    if [a['backend'] for a in audits]!=['integer','rtl']:raise ValueError('Expected integer and RTL runs')
    for root,audit in zip(roots,audits):
        if not audit['integration_passed']:raise AssertionError('Incomplete integration run')
        for name,digest in audit.get('child_audit_sha256',{}).items():
            if hashlib.sha256((root/name).read_bytes()).hexdigest()!=digest:raise AssertionError('Child audit hash mismatch')
    torch.set_num_threads(1)
    protocol=json.loads((roots[1]/'protocol.json').read_text())
    reference={r['seed']:r for r in audits[0]['seeds']}; rows=[]
    if set(reference)!={r['seed'] for r in audits[1]['seeds']}:raise AssertionError('Training seeds differ')
    for actual in audits[1]['seeds']:
        expected=reference[actual['seed']]
        for field in ('steps','trajectory_sha256','checkpoint_sha256','deployed_state_sha256','history','fresh_final','passed'):
            if actual[field]!=expected[field]:raise AssertionError(f"Seed {actual['seed']} differs: {field}")
        for root in roots:
            directory=root/f"seed_{actual['seed']}"
            path=directory/'transitions.jsonl'
            if hashlib.sha256(path.read_bytes()).hexdigest()!=actual['trajectory_sha256']:raise AssertionError('Transition log hash mismatch')
            for step,wanted in actual['checkpoint_sha256'].items():
                path=directory/('initial_state.json' if step=='0' else f'state_{step}.json')
                payload=json.loads(path.read_text());saved=payload.pop('state_and_normalization_sha256')
                if saved!=wanted or hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()!=wanted:
                    raise AssertionError('State/normalization checkpoint hash mismatch')
            payload=json.loads((directory/'deployed_state.json').read_text());saved=payload.pop('state_and_normalization_sha256')
            if saved!=actual['deployed_state_sha256'] or hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()!=saved:
                raise AssertionError('Deployed checkpoint hash mismatch')
        replay=normalized_pendulum_replay(roots[1]/f"seed_{actual['seed']}",protocol['config'],protocol['fresh_final_evaluation_seeds'])
        if replay['returns']!=actual['fresh_final']['returns'] or replay['terminations']!=actual['fresh_final']['terminations']:raise AssertionError('Deployed policy replay differs')
        rows.append({'seed':actual['seed'],'steps':actual['steps'],'checkpoints':len(actual['checkpoint_sha256']),
                     'fresh_episodes':len(actual['fresh_final']['returns'])})
    result={'passed':True,'seeds':rows,'matched_training_transitions':sum(r['steps'] for r in rows),
        'matched_checkpoints':sum(r['checkpoints'] for r in rows),'matched_fresh_episodes':sum(r['fresh_episodes'] for r in rows),
        'audit_sha256':[hashlib.sha256((p/'audit.json').read_bytes()).hexdigest() for p in roots],
        'scope':'Independent autonomous integer and RTL loops, identical normalized trajectories, complete state checkpoints and evaluation results'}
    (roots[1]/'integer_equivalence.json').write_text(json.dumps(result,indent=2)+'\n');return result


def pendulum_legacy_main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=ROOT/'runs/avg_pendulum_demo')
    p.add_argument('--seeds',type=int,nargs='+',default=[7,11,19]);p.add_argument('--steps',type=int,default=20000)
    p.add_argument('--eval-every',type=int,default=5000);p.add_argument('--hidden',type=int,default=3)
    p.add_argument('--actor-lr',type=float,default=3e-4);p.add_argument('--critic-lr',type=float,default=.0021)
    p.add_argument('--alpha',type=float,default=.03);p.add_argument('--gamma',type=float,default=.99)
    p.add_argument('--reward-scale',type=float,default=.1);p.add_argument('--eval-seed-start',type=int,default=10000)
    p.add_argument('--task',choices=['swingup','balance'],default='swingup')
    a=p.parse_args()
    if min(a.steps,a.eval_every,a.hidden)<1:p.error('Require positive steps, evaluation interval and hidden width')
    report=run_pendulum_legacy(a.output,seeds=a.seeds,steps=a.steps,eval_every=a.eval_every,hidden=a.hidden,actor_lr=a.actor_lr,
               critic_lr=a.critic_lr,alpha=a.alpha,gamma=a.gamma,reward_scale=a.reward_scale,eval_seed_start=a.eval_seed_start,task=a.task)
    print(json.dumps({k:v for k,v in report.items() if k!='seeds'},indent=2))
    return 0 if report['passed'] else 1


def run_avg_flow():
    """AVG RTL generation, verification and closed-loop tools in this flow."""
    index = sys.argv.index('--avg')
    if len(sys.argv) <= index + 1:
        raise SystemExit('--avg requires one of: tests, tile, heads, action, transition, session, integer, rtl, numerics, equivalence, presentation, pendulum')
    mode = sys.argv.pop(index + 1)
    sys.argv.pop(index)
    emit_avg_rtl()
    if mode == 'tests':
        torch.set_num_threads(1)
        suite = unittest.TestSuite()
        classes = [value for key, value in globals().items() if key.startswith('test_avg') and isinstance(value, type) and issubclass(value, unittest.TestCase)]
        for cls in classes:
            suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(cls))
        return 0 if unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful() else 1
    if mode == 'serial':return avg_serial_math_cli()
    commands = {'software': 'pendulum_legacy_main', 'tile': 'avg_tile_bridge_main', 'heads': 'avg_head_bridge_main', 'action': 'avg_action_bridge_main', 'transition': 'avg_transition_bridge_main', 'session': 'avg_rtl_session_cli', 'integer': 'avg_pendulum_fixed_demo_cli', 'rtl': 'avg_pendulum_rtl_demo_cli', 'numerics': 'avg_demo_numerics_cli', 'equivalence': 'avg_demo_equivalence_cli', 'presentation': 'avg_demo_presentation_cli', 'pendulum':'normalized_pendulum_cli'}
    if mode not in commands:
        raise SystemExit('Unknown AVG flow mode: ' + mode)
    return globals()[commands[mode]]()

if __name__ == "__main__":
    raise SystemExit(main())
