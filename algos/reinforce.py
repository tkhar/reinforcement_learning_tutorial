"""REINFORCE -- the vanilla Monte Carlo policy gradient.

Family : policy-based, on-policy, discrete or continuous.
Key ideas it demonstrates:
  * The score-function estimator: grad J = E[ grad log pi(a|s) * G_t ].
  * Reward-to-go returns G_t (lower variance than using the full-episode return).
  * An optional learned value baseline V(s) subtracted from G_t. This does NOT
    bootstrap -- returns are still pure Monte Carlo -- it only reduces variance.

Contrast with A2C: REINFORCE waits for whole episodes and uses Monte Carlo
returns, whereas A2C bootstraps with the critic after just n steps.
"""
from __future__ import annotations

import os

import numpy as np
import torch

from common.buffers import discount_cumsum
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
    lr=3e-3,
    gamma=0.99,
    steps_per_batch=5_000,
    use_baseline=True,
):
    set_seed(seed)
    env = make_env(env_id, seed=seed)
    obs_dim, act_dim, is_discrete, _ = env_dims(env)

    if is_discrete:
        actor = CategoricalActor(obs_dim, act_dim, hidden).to(device)
    else:
        actor = GaussianActor(obs_dim, act_dim, hidden).to(device)
    critic = VCritic(obs_dim, hidden).to(device) if use_baseline else None

    pi_opt = torch.optim.Adam(actor.parameters(), lr=lr)
    v_opt = torch.optim.Adam(critic.parameters(), lr=lr) if use_baseline else None
    logger = Logger(run_dir, "REINFORCE", env_id)

    def policy_logp(obs_t, act_t):
        dist = actor.distribution(obs_t)
        logp = dist.log_prob(act_t)
        if not is_discrete:
            logp = logp.sum(axis=-1)
        return logp

    step = 0
    while step < total_steps:
        # ---- collect a batch of complete episodes ----
        b_obs, b_act, b_ret = [], [], []
        collected = 0
        while collected < steps_per_batch:
            obs, _ = env.reset()
            ep_obs, ep_act, ep_rew = [], [], []
            done = False
            while not done:
                obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
                with torch.no_grad():
                    dist = actor.distribution(obs_t)
                    a = dist.sample()
                action = a.cpu().numpy()
                env_action = int(action) if is_discrete else action
                next_obs, reward, terminated, truncated, _ = env.step(env_action)
                ep_obs.append(obs)
                ep_act.append(action)
                ep_rew.append(reward)
                obs = next_obs
                done = terminated or truncated

            step += len(ep_rew)
            collected += len(ep_rew)
            logger.log_episode(step, float(np.sum(ep_rew)), len(ep_rew))
            # Reward-to-go (Monte Carlo) returns for this episode.
            returns = discount_cumsum(np.asarray(ep_rew, dtype=np.float32), gamma)
            b_obs.extend(ep_obs)
            b_act.extend(ep_act)
            b_ret.extend(returns)
            logger.maybe_print(step, total_steps)

        obs_t = torch.as_tensor(np.asarray(b_obs), dtype=torch.float32, device=device)
        act_t = torch.as_tensor(np.asarray(b_act), device=device)
        ret_t = torch.as_tensor(np.asarray(b_ret), dtype=torch.float32, device=device)

        # ---- advantage = return - baseline ----
        if use_baseline:
            with torch.no_grad():
                adv = ret_t - critic(obs_t)
        else:
            adv = ret_t
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        # ---- policy gradient step ----
        logp = policy_logp(obs_t, act_t)
        pi_loss = -(logp * adv).mean()
        pi_opt.zero_grad()
        pi_loss.backward()
        pi_opt.step()

        # ---- fit the baseline to Monte Carlo returns ----
        if use_baseline:
            for _ in range(5):
                v_loss = ((critic(obs_t) - ret_t) ** 2).mean()
                v_opt.zero_grad()
                v_loss.backward()
                v_opt.step()

    env.close()
    logger.save(config=dict(algo="REINFORCE", env_id=env_id, seed=seed,
                            total_steps=total_steps, use_baseline=use_baseline))
    torch.save({"algo": "REINFORCE", "actor": actor, "env_id": env_id,
                "is_discrete": is_discrete}, os.path.join(run_dir, "model.pt"))
    return logger
