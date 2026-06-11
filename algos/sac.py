"""SAC -- Soft Actor-Critic.

Family : actor-critic, off-policy, continuous actions only.
Key ideas it demonstrates:
  * Maximum-entropy RL: maximize reward PLUS policy entropy, so the agent stays
    stochastic and explores well. The trade-off is set by a temperature alpha.
  * Twin Q-networks + target networks: take the min of two critics to fight the
    overestimation bias (clipped double-Q).
  * The reparameterization trick: actions are sampled as a = tanh(mu + sigma*eps)
    so gradients flow from the critic back into the policy.
  * Automatic entropy tuning: alpha is learned to hit a target entropy.
  * Polyak (soft) updates of the target networks.

Contrast with DQN: same off-policy replay machinery, but for continuous actions
and with a stochastic, entropy-regularized policy instead of epsilon-greedy.
"""
from __future__ import annotations

import copy
import itertools
import os

import numpy as np
import torch

from common.buffers import ReplayBuffer
from common.logger import Logger
from common.networks import ContinuousQ, SquashedGaussianActor
from common.utils import env_dims, make_env, set_seed


def train(
    env_id,
    run_dir,
    seed=0,
    total_steps=200_000,
    device="cpu",
    hidden=(256, 256),
    lr=3e-4,
    gamma=0.99,
    polyak=0.995,
    buffer_size=1_000_000,
    batch_size=256,
    start_learning=5_000,
    update_after=1_000,
    target_entropy=None,
):
    set_seed(seed)
    env = make_env(env_id, seed=seed)
    obs_dim, act_dim, is_discrete, act_limit = env_dims(env)
    assert not is_discrete, "SAC only supports continuous action spaces."

    actor = SquashedGaussianActor(obs_dim, act_dim, act_limit, hidden).to(device)
    q1 = ContinuousQ(obs_dim, act_dim, hidden).to(device)
    q2 = ContinuousQ(obs_dim, act_dim, hidden).to(device)
    q1_t, q2_t = copy.deepcopy(q1), copy.deepcopy(q2)
    for p in itertools.chain(q1_t.parameters(), q2_t.parameters()):
        p.requires_grad_(False)

    pi_opt = torch.optim.Adam(actor.parameters(), lr=lr)
    q_opt = torch.optim.Adam(itertools.chain(q1.parameters(), q2.parameters()), lr=lr)

    # Automatic temperature (alpha) tuning. We optimize log_alpha for stability.
    if target_entropy is None:
        target_entropy = -float(act_dim)
    log_alpha = torch.zeros(1, device=device, requires_grad=True)
    alpha_opt = torch.optim.Adam([log_alpha], lr=lr)

    buf = ReplayBuffer(obs_dim, act_dim, buffer_size, device)
    logger = Logger(run_dir, "SAC", env_id)

    obs, _ = env.reset(seed=seed)
    ep_return, ep_len = 0.0, 0

    for step in range(1, total_steps + 1):
        # ----- act (random warm-up, then stochastic policy) -----
        if step < start_learning:
            action = env.action_space.sample()
        else:
            with torch.no_grad():
                a, _ = actor(torch.as_tensor(obs, dtype=torch.float32, device=device))
                action = a.cpu().numpy()

        next_obs, reward, terminated, truncated, _ = env.step(action)
        buf.add(obs, action, reward, next_obs, float(terminated))
        obs = next_obs
        ep_return += reward
        ep_len += 1

        if terminated or truncated:
            logger.log_episode(step, ep_return, ep_len)
            obs, _ = env.reset()
            ep_return, ep_len = 0.0, 0

        # ----- learn -----
        if step >= update_after and step >= batch_size:
            batch = buf.sample(batch_size)
            o, a = batch["obs"], batch["acts"]
            r, no, d = batch["rews"], batch["next_obs"], batch["done"]
            alpha = log_alpha.exp().detach()

            # --- critic update: soft Bellman backup ---
            with torch.no_grad():
                a2, logp2 = actor(no)
                q_targ = torch.min(q1_t(no, a2), q2_t(no, a2)) - alpha * logp2
                backup = r + gamma * (1.0 - d) * q_targ
            q1_loss = ((q1(o, a) - backup) ** 2).mean()
            q2_loss = ((q2(o, a) - backup) ** 2).mean()
            q_loss = q1_loss + q2_loss
            q_opt.zero_grad()
            q_loss.backward()
            q_opt.step()

            # --- actor update: maximize Q - alpha * logp ---
            for p in itertools.chain(q1.parameters(), q2.parameters()):
                p.requires_grad_(False)
            pi, logp_pi = actor(o)
            q_pi = torch.min(q1(o, pi), q2(o, pi))
            pi_loss = (alpha * logp_pi - q_pi).mean()
            pi_opt.zero_grad()
            pi_loss.backward()
            pi_opt.step()
            for p in itertools.chain(q1.parameters(), q2.parameters()):
                p.requires_grad_(True)

            # --- temperature update ---
            alpha_loss = -(log_alpha * (logp_pi.detach() + target_entropy)).mean()
            alpha_opt.zero_grad()
            alpha_loss.backward()
            alpha_opt.step()

            # --- soft-update target networks ---
            with torch.no_grad():
                for net, net_t in ((q1, q1_t), (q2, q2_t)):
                    for p, p_t in zip(net.parameters(), net_t.parameters()):
                        p_t.mul_(polyak).add_((1 - polyak) * p)

        logger.maybe_print(step, total_steps)

    env.close()
    logger.save(config=dict(algo="SAC", env_id=env_id, seed=seed,
                            total_steps=total_steps))
    torch.save({"algo": "SAC", "actor": actor, "env_id": env_id,
                "is_discrete": False}, os.path.join(run_dir, "model.pt"))
    return logger
