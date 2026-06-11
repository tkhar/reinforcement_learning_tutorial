"""PPO -- Proximal Policy Optimization (clipped objective).

Family : actor-critic, on-policy, discrete or continuous.
Key ideas it demonstrates:
  * Importance sampling ratio r = pi_new(a|s) / pi_old(a|s) lets us reuse the
    same on-policy batch for several gradient epochs.
  * The clipped surrogate objective keeps r within [1-eps, 1+eps] so the policy
    never moves too far from the data-collecting policy in one update.
  * Generalized Advantage Estimation (GAE-lambda) for low-variance advantages.
  * Minibatching + multiple epochs -> much better sample efficiency than A2C.
"""
from __future__ import annotations

import os

import numpy as np
import torch

from common.buffers import RolloutBuffer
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
    lr=3e-4,
    gamma=0.99,
    lam=0.95,
    steps_per_batch=2_048,
    epochs=10,
    minibatch_size=64,
    clip_ratio=0.2,
    value_coef=0.5,
    entropy_coef=0.0,
    max_grad_norm=0.5,
    target_kl=0.02,
):
    set_seed(seed)
    env = make_env(env_id, seed=seed)
    obs_dim, act_dim, is_discrete, _ = env_dims(env)

    if is_discrete:
        actor = CategoricalActor(obs_dim, act_dim, hidden).to(device)
    else:
        actor = GaussianActor(obs_dim, act_dim, hidden).to(device)
    critic = VCritic(obs_dim, hidden).to(device)
    pi_opt = torch.optim.Adam(actor.parameters(), lr=lr)
    v_opt = torch.optim.Adam(critic.parameters(), lr=lr)
    buf = RolloutBuffer(obs_dim, 1 if is_discrete else act_dim, steps_per_batch,
                        device, gamma, lam)
    logger = Logger(run_dir, "PPO", env_id)

    def logp_entropy(obs_t, act_t):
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
        # ---- collect a fresh on-policy rollout ----
        for t in range(steps_per_batch):
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
            with torch.no_grad():
                dist = actor.distribution(obs_t)
                a = dist.sample()
                logp = dist.log_prob(a)
                if not is_discrete:
                    logp = logp.sum(axis=-1)
                v = critic(obs_t)
            action = a.cpu().numpy()
            env_action = int(action) if is_discrete else action
            next_obs, reward, terminated, truncated, _ = env.step(env_action)

            store_a = action if not is_discrete else np.array([action])
            buf.add(obs, store_a, reward, float(v), float(logp))

            obs = next_obs
            ep_return += reward
            ep_len += 1
            step += 1

            timeout = truncated or (t == steps_per_batch - 1)
            if terminated or timeout:
                if terminated:
                    last_val = 0.0
                else:
                    with torch.no_grad():
                        last_val = float(critic(torch.as_tensor(
                            obs, dtype=torch.float32, device=device)))
                buf.finish_path(last_val)
                if terminated or truncated:
                    logger.log_episode(step, ep_return, ep_len)
                    obs, _ = env.reset()
                    ep_return, ep_len = 0.0, 0

        # ---- PPO update: multiple epochs over minibatches ----
        data = buf.get(normalize_adv=True)
        obs_b, ret_b = data["obs"], data["ret"]
        adv_b, logp_old = data["adv"], data["logp"]
        act_b = data["acts"].long().squeeze(-1) if is_discrete else data["acts"]

        n = steps_per_batch
        idx = np.arange(n)
        for _ in range(epochs):
            np.random.shuffle(idx)
            approx_kl = 0.0
            for start in range(0, n, minibatch_size):
                mb = idx[start:start + minibatch_size]
                logp, ent = logp_entropy(obs_b[mb], act_b[mb])
                ratio = torch.exp(logp - logp_old[mb])
                clip_adv = torch.clamp(ratio, 1 - clip_ratio, 1 + clip_ratio) * adv_b[mb]
                pi_loss = -(torch.min(ratio * adv_b[mb], clip_adv)).mean()
                pi_loss = pi_loss - entropy_coef * ent.mean()

                pi_opt.zero_grad()
                pi_loss.backward()
                torch.nn.utils.clip_grad_norm_(actor.parameters(), max_grad_norm)
                pi_opt.step()

                v_loss = ((critic(obs_b[mb]) - ret_b[mb]) ** 2).mean()
                v_opt.zero_grad()
                (value_coef * v_loss).backward()
                torch.nn.utils.clip_grad_norm_(critic.parameters(), max_grad_norm)
                v_opt.step()

                approx_kl = (logp_old[mb] - logp).mean().item()
            # Early-stop the epoch loop if the policy moved too far (trust region).
            if target_kl is not None and approx_kl > 1.5 * target_kl:
                break

        logger.maybe_print(step, total_steps)

    env.close()
    logger.save(config=dict(algo="PPO", env_id=env_id, seed=seed,
                            total_steps=total_steps, clip_ratio=clip_ratio))
    torch.save({"algo": "PPO", "actor": actor, "env_id": env_id,
                "is_discrete": is_discrete}, os.path.join(run_dir, "model.pt"))
    return logger
