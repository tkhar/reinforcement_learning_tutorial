"""Small shared helpers: seeding, env creation, action-space introspection."""
from __future__ import annotations

import random

import gymnasium as gym
import numpy as np
import torch


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_env(env_id, seed=None, render_mode=None):
    env = gym.make(env_id, render_mode=render_mode)
    if seed is not None:
        env.reset(seed=seed)
        env.action_space.seed(seed)
        env.observation_space.seed(seed)
    return env


def env_dims(env):
    """Return (obs_dim, act_dim, is_discrete, act_limit)."""
    obs_dim = int(np.prod(env.observation_space.shape))
    if isinstance(env.action_space, gym.spaces.Discrete):
        return obs_dim, int(env.action_space.n), True, None
    act_dim = int(np.prod(env.action_space.shape))
    act_limit = float(env.action_space.high[0])
    return obs_dim, act_dim, False, act_limit


def get_device(name="cpu"):
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)
