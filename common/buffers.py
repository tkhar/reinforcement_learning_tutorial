"""Experience storage: a replay buffer (off-policy) and a rollout buffer (on-policy).

The two buffers embody the on-policy vs off-policy distinction:

* ReplayBuffer keeps a large pool of past transitions that can be re-sampled
  many times -- this is what makes DQN and SAC sample-efficient and off-policy.
* RolloutBuffer holds a single fresh batch of on-policy experience, computes
  advantages with GAE, and is discarded after the update -- the on-policy way.
"""
from __future__ import annotations

import numpy as np
import torch


class ReplayBuffer:
    """FIFO replay buffer for off-policy algorithms (DQN, SAC)."""

    def __init__(self, obs_dim, act_dim, size, device):
        self.obs = np.zeros((size, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((size, obs_dim), dtype=np.float32)
        self.acts = np.zeros((size, act_dim), dtype=np.float32)
        self.rews = np.zeros(size, dtype=np.float32)
        self.done = np.zeros(size, dtype=np.float32)
        self.ptr, self.size, self.max_size = 0, 0, size
        self.device = device

    def add(self, obs, act, rew, next_obs, done):
        self.obs[self.ptr] = obs
        self.acts[self.ptr] = act
        self.rews[self.ptr] = rew
        self.next_obs[self.ptr] = next_obs
        self.done[self.ptr] = done
        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)

    def sample(self, batch_size):
        idx = np.random.randint(0, self.size, size=batch_size)
        t = lambda x: torch.as_tensor(x, device=self.device)
        return dict(
            obs=t(self.obs[idx]),
            acts=t(self.acts[idx]),
            rews=t(self.rews[idx]),
            next_obs=t(self.next_obs[idx]),
            done=t(self.done[idx]),
        )


def discount_cumsum(x, discount):
    """Compute discounted cumulative sums of a 1D array (right to left)."""
    out = np.zeros_like(x, dtype=np.float32)
    running = 0.0
    for t in reversed(range(len(x))):
        running = x[t] + discount * running
        out[t] = running
    return out


class RolloutBuffer:
    """On-policy buffer with Generalized Advantage Estimation (GAE).

    Used by REINFORCE, A2C and PPO. After collecting a batch of steps you call
    `finish_path` at every episode boundary (and at the end of the rollout) to
    compute advantages and returns, then `get` to retrieve the flat batch.
    """

    def __init__(self, obs_dim, act_dim, size, device, gamma=0.99, lam=0.95):
        self.obs = np.zeros((size, obs_dim), dtype=np.float32)
        self.acts = np.zeros((size, act_dim), dtype=np.float32)
        self.rews = np.zeros(size, dtype=np.float32)
        self.vals = np.zeros(size, dtype=np.float32)
        self.logp = np.zeros(size, dtype=np.float32)
        self.adv = np.zeros(size, dtype=np.float32)
        self.ret = np.zeros(size, dtype=np.float32)
        self.gamma, self.lam = gamma, lam
        self.ptr, self.path_start, self.max_size = 0, 0, size
        self.device = device

    def add(self, obs, act, rew, val, logp):
        assert self.ptr < self.max_size
        self.obs[self.ptr] = obs
        self.acts[self.ptr] = act
        self.rews[self.ptr] = rew
        self.vals[self.ptr] = val
        self.logp[self.ptr] = logp
        self.ptr += 1

    def finish_path(self, last_val=0.0):
        """Compute GAE advantages and reward-to-go returns for the latest path.

        `last_val` is the bootstrapped value of the state after the final stored
        step: 0 if the episode terminated, else V(s_last) for a cut-off episode.
        """
        sl = slice(self.path_start, self.ptr)
        rews = np.append(self.rews[sl], last_val)
        vals = np.append(self.vals[sl], last_val)

        # GAE-lambda advantage: delta_t = r_t + gamma*V(s_{t+1}) - V(s_t)
        deltas = rews[:-1] + self.gamma * vals[1:] - vals[:-1]
        self.adv[sl] = discount_cumsum(deltas, self.gamma * self.lam)
        # Reward-to-go (used as the critic's regression target).
        self.ret[sl] = discount_cumsum(rews, self.gamma)[:-1]
        self.path_start = self.ptr

    def get(self, normalize_adv=True):
        assert self.ptr == self.max_size, "buffer must be full before get()"
        self.ptr, self.path_start = 0, 0
        adv = self.adv.copy()
        if normalize_adv:
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        t = lambda x: torch.as_tensor(x, device=self.device)
        return dict(
            obs=t(self.obs),
            acts=t(self.acts),
            ret=t(self.ret),
            adv=t(adv),
            logp=t(self.logp),
        )
