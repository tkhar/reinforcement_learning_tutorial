"""DQN -- Deep Q-Network.

Family : value-based, off-policy, discrete actions only.
Key ideas it demonstrates:
  * Replay buffer (break correlation between consecutive samples).
  * Target network (a slowly-updated copy that stabilizes the TD target).
  * TD(0) bootstrapping: y = r + gamma * max_a' Q_target(s', a').
  * epsilon-greedy exploration with a linear decay schedule.

Double DQN (on by default) decouples action *selection* from action
*evaluation* in the target, which reduces the well-known overestimation bias.
"""
from __future__ import annotations

import copy
import os

import numpy as np
import torch
import torch.nn as nn

from common.buffers import ReplayBuffer
from common.logger import Logger
from common.networks import QNetwork
from common.utils import env_dims, make_env, set_seed


def train(
    env_id,
    run_dir,
    seed=0,
    total_steps=200_000,
    device="cpu",
    hidden=(128, 128),
    lr=1e-3,
    gamma=0.99,
    buffer_size=100_000,
    batch_size=128,
    start_learning=1_000,
    train_freq=1,
    target_update_freq=500,
    eps_start=1.0,
    eps_end=0.05,
    eps_decay_steps=50_000,
    double_dqn=True,
):
    set_seed(seed)
    env = make_env(env_id, seed=seed)
    obs_dim, n_actions, is_discrete, _ = env_dims(env)
    assert is_discrete, "DQN only supports discrete action spaces."

    q = QNetwork(obs_dim, n_actions, hidden).to(device)
    q_target = copy.deepcopy(q)
    for p in q_target.parameters():
        p.requires_grad_(False)
    opt = torch.optim.Adam(q.parameters(), lr=lr)
    buf = ReplayBuffer(obs_dim, 1, buffer_size, device)
    logger = Logger(run_dir, "DQN", env_id)

    def epsilon(step):
        frac = min(1.0, step / eps_decay_steps)
        return eps_start + frac * (eps_end - eps_start)

    obs, _ = env.reset(seed=seed)
    ep_return, ep_len = 0.0, 0

    for step in range(1, total_steps + 1):
        # ----- act (epsilon-greedy) -----
        if step < start_learning or np.random.rand() < epsilon(step):
            action = env.action_space.sample()
        else:
            with torch.no_grad():
                qv = q(torch.as_tensor(obs, dtype=torch.float32, device=device))
                action = int(qv.argmax().item())

        next_obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        # Only `terminated` (a real terminal state) zeroes the bootstrap target;
        # time-limit truncation should still bootstrap from the next state.
        buf.add(obs, action, reward, next_obs, float(terminated))

        obs = next_obs
        ep_return += reward
        ep_len += 1

        if done:
            logger.log_episode(step, ep_return, ep_len)
            obs, _ = env.reset()
            ep_return, ep_len = 0.0, 0

        # ----- learn -----
        if step >= start_learning and step % train_freq == 0:
            batch = buf.sample(batch_size)
            o, a = batch["obs"], batch["acts"].long().squeeze(-1)
            r, no, d = batch["rews"], batch["next_obs"], batch["done"]

            q_sa = q(o).gather(1, a.unsqueeze(-1)).squeeze(-1)
            with torch.no_grad():
                if double_dqn:
                    next_a = q(no).argmax(dim=1, keepdim=True)
                    next_q = q_target(no).gather(1, next_a).squeeze(-1)
                else:
                    next_q = q_target(no).max(dim=1).values
                target = r + gamma * (1.0 - d) * next_q

            loss = nn.functional.smooth_l1_loss(q_sa, target)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(q.parameters(), 10.0)
            opt.step()

        if step % target_update_freq == 0:
            q_target.load_state_dict(q.state_dict())

        logger.maybe_print(step, total_steps)

    env.close()
    logger.save(config=dict(algo="DQN", env_id=env_id, seed=seed,
                            total_steps=total_steps, double_dqn=double_dqn))
    torch.save({"algo": "DQN", "actor": q, "env_id": env_id},
               os.path.join(run_dir, "model.pt"))
    return logger
