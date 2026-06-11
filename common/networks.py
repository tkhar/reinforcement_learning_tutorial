"""Neural network building blocks shared by every algorithm.

Keeping all the policy/value architectures in one place makes it easy to see
exactly what differs between, say, a discrete DQN Q-network and the squashed
Gaussian policy that SAC needs. Each class is intentionally small.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical, Normal


def mlp(sizes, activation=nn.Tanh, output_activation=nn.Identity):
    """Build a simple multi-layer perceptron from a list of layer sizes."""
    layers = []
    for i in range(len(sizes) - 1):
        act = activation if i < len(sizes) - 2 else output_activation
        layers += [nn.Linear(sizes[i], sizes[i + 1]), act()]
    return nn.Sequential(*layers)


# --------------------------------------------------------------------------- #
# Value-based (DQN)
# --------------------------------------------------------------------------- #
class QNetwork(nn.Module):
    """Maps a state to one Q-value per discrete action: Q(s, .)."""

    def __init__(self, obs_dim, n_actions, hidden=(128, 128)):
        super().__init__()
        self.net = mlp([obs_dim, *hidden, n_actions], nn.ReLU)

    def forward(self, obs):
        return self.net(obs)


# --------------------------------------------------------------------------- #
# Stochastic policies for policy-gradient methods (REINFORCE / A2C / PPO)
# --------------------------------------------------------------------------- #
class CategoricalActor(nn.Module):
    """Discrete policy: state -> logits -> Categorical distribution."""

    def __init__(self, obs_dim, n_actions, hidden=(64, 64)):
        super().__init__()
        self.logits_net = mlp([obs_dim, *hidden, n_actions], nn.Tanh)

    def distribution(self, obs):
        return Categorical(logits=self.logits_net(obs))


class GaussianActor(nn.Module):
    """Continuous policy: state -> Normal(mean, std) with a state-independent std.

    A single learnable log-std vector (not conditioned on the state) is the
    standard, stable choice for on-policy methods like PPO/A2C.
    """

    def __init__(self, obs_dim, act_dim, hidden=(64, 64)):
        super().__init__()
        self.mu_net = mlp([obs_dim, *hidden, act_dim], nn.Tanh)
        self.log_std = nn.Parameter(-0.5 * torch.ones(act_dim))

    def distribution(self, obs):
        mu = self.mu_net(obs)
        std = torch.exp(self.log_std)
        return Normal(mu, std)


class VCritic(nn.Module):
    """State-value baseline V(s) used by the actor-critic family."""

    def __init__(self, obs_dim, hidden=(64, 64)):
        super().__init__()
        self.v_net = mlp([obs_dim, *hidden, 1], nn.Tanh)

    def forward(self, obs):
        return self.v_net(obs).squeeze(-1)


# --------------------------------------------------------------------------- #
# SAC-specific networks (continuous, off-policy, max-entropy)
# --------------------------------------------------------------------------- #
LOG_STD_MIN, LOG_STD_MAX = -20, 2


class SquashedGaussianActor(nn.Module):
    """SAC policy: a Gaussian squashed through tanh to respect action bounds.

    Returns both the sampled action and its log-probability. The tanh squashing
    requires the change-of-variables correction term to keep log-probs exact --
    that correction is the slightly cryptic `softplus` line below.
    """

    def __init__(self, obs_dim, act_dim, act_limit, hidden=(256, 256)):
        super().__init__()
        self.trunk = mlp([obs_dim, *hidden], nn.ReLU, nn.ReLU)
        self.mu_layer = nn.Linear(hidden[-1], act_dim)
        self.log_std_layer = nn.Linear(hidden[-1], act_dim)
        self.act_limit = act_limit

    def forward(self, obs, deterministic=False, with_logprob=True):
        h = self.trunk(obs)
        mu = self.mu_layer(h)
        log_std = torch.clamp(self.log_std_layer(h), LOG_STD_MIN, LOG_STD_MAX)
        std = torch.exp(log_std)
        dist = Normal(mu, std)

        # Reparameterized sample so gradients flow through the sampling step.
        u = mu if deterministic else dist.rsample()

        if with_logprob:
            logp = dist.log_prob(u).sum(axis=-1)
            # Correction for tanh squashing (SAC appendix C).
            logp -= (2 * (np.log(2) - u - F.softplus(-2 * u))).sum(axis=-1)
        else:
            logp = None

        action = torch.tanh(u) * self.act_limit
        return action, logp


class ContinuousQ(nn.Module):
    """SAC critic: Q(s, a) for continuous actions."""

    def __init__(self, obs_dim, act_dim, hidden=(256, 256)):
        super().__init__()
        self.q = mlp([obs_dim + act_dim, *hidden, 1], nn.ReLU)

    def forward(self, obs, act):
        return self.q(torch.cat([obs, act], dim=-1)).squeeze(-1)
