"""A2C -- Advantage Actor-Critic (synchronous, single environment).

Family : actor-critic, on-policy, discrete or continuous.
Key ideas it demonstrates:
  * n-step returns: collect n steps, then bootstrap with the critic
        R_t = r_t + gamma*r_{t+1} + ... + gamma^k * V(s_{t+k}).
    This is the bias/variance knob between TD(0) (n=1) and Monte Carlo (n=inf).
  * Advantage A(s,a) = R_t - V(s) drives the policy gradient.
  * One gradient step per rollout (no replay, no multiple epochs) -> on-policy.
  * An entropy bonus to keep exploring.

Contrast with PPO: A2C does a single, unconstrained gradient step per batch.
PPO reuses the same batch for several epochs but clips to stay near the old
policy, trading compute for sample efficiency and stability.
"""
from __future__ import annotations

import os

import numpy as np
import torch

from common.logger import Logger
from common.networks import CategoricalActor, GaussianActor, VCritic
from common.utils import env_dims, make_env, set_seed


def train(
    env_id,
    run_dir,
    seed=0,
    total_steps=200_000,
    device="cpu",
    hidden=(64, 64),
    lr=7e-4,
    gamma=0.99,
    n_steps=8,
    value_coef=0.5,
    entropy_coef=0.01,
    max_grad_norm=0.5,
):
    set_seed(seed)
    env = make_env(env_id, seed=seed)
    obs_dim, act_dim, is_discrete, _ = env_dims(env)

    if is_discrete:
        actor = CategoricalActor(obs_dim, act_dim, hidden).to(device)
    else:
        actor = GaussianActor(obs_dim, act_dim, hidden).to(device)
    critic = VCritic(obs_dim, hidden).to(device)
    opt = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=lr)
    logger = Logger(run_dir, "A2C", env_id)

    def act_logp_entropy(obs_t, act_t):
        dist = actor.distribution(obs_t)
        logp = dist.log_prob(act_t)
        ent = dist.entropy()
        if not is_discrete:
            logp = logp.sum(axis=-1)
            ent = ent.sum(axis=-1)
        return logp, ent

    obs, _ = env.reset(seed=seed)
    ep_return, ep_len = 0.0, 0
    step = 0

    while step < total_steps:
        obs_buf, act_buf, rew_buf, val_buf, done_buf = [], [], [], [], []

        # ---- collect n steps of on-policy experience ----
        for _ in range(n_steps):
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
            with torch.no_grad():
                dist = actor.distribution(obs_t)
                a = dist.sample()
                v = critic(obs_t)
            action = a.cpu().numpy()
            env_action = int(action) if is_discrete else action
            next_obs, reward, terminated, truncated, _ = env.step(env_action)

            obs_buf.append(obs)
            act_buf.append(action)
            rew_buf.append(reward)
            val_buf.append(float(v))
            done_buf.append(float(terminated))

            obs = next_obs
            ep_return += reward
            ep_len += 1
            step += 1

            if terminated or truncated:
                logger.log_episode(step, ep_return, ep_len)
                obs, _ = env.reset()
                ep_return, ep_len = 0.0, 0

        # ---- bootstrap and compute n-step returns backwards ----
        with torch.no_grad():
            last_v = float(critic(torch.as_tensor(obs, dtype=torch.float32, device=device)))
        returns = np.zeros(len(rew_buf), dtype=np.float32)
        R = last_v
        for t in reversed(range(len(rew_buf))):
            R = rew_buf[t] + gamma * R * (1.0 - done_buf[t])
            returns[t] = R

        obs_t = torch.as_tensor(np.asarray(obs_buf), dtype=torch.float32, device=device)
        act_t = torch.as_tensor(np.asarray(act_buf), device=device)
        ret_t = torch.as_tensor(returns, device=device)

        values = critic(obs_t)
        adv = (ret_t - values).detach()
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        logp, ent = act_logp_entropy(obs_t, act_t)
        pi_loss = -(logp * adv).mean()
        v_loss = ((ret_t - values) ** 2).mean()
        loss = pi_loss + value_coef * v_loss - entropy_coef * ent.mean()

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(actor.parameters()) + list(critic.parameters()), max_grad_norm
        )
        opt.step()

        logger.maybe_print(step, total_steps)

    env.close()
    logger.save(config=dict(algo="A2C", env_id=env_id, seed=seed,
                            total_steps=total_steps, n_steps=n_steps))
    torch.save({"algo": "A2C", "actor": actor, "env_id": env_id,
                "is_discrete": is_discrete}, os.path.join(run_dir, "model.pt"))
    return logger
