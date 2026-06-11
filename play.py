"""Watch a trained agent act -- this is where the visuals happen.

Examples
--------
    python play.py --run runs/LunarLander-v3/ppo_seed0 --episodes 5
    python play.py --run runs/LunarLanderContinuous-v3/sac_seed0

Loads the saved policy and renders episodes with a window (render_mode="human").
Use --record to instead save an .mp4 (requires the moviepy/ffmpeg extra).
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import torch

from common.utils import make_env

# Networks must be importable so torch.load can reconstruct the saved modules.
import common.networks  # noqa: F401
import envs  # noqa: F401  (registers CarNav-v0 / CarNavContinuous-v0)


def select_action(ckpt, actor, obs, device):
    obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
    algo = ckpt["algo"]
    with torch.no_grad():
        if algo == "DQN":
            return int(actor(obs_t).argmax().item())
        if algo == "SAC":
            a, _ = actor(obs_t, deterministic=True)
            return a.cpu().numpy()
        # Policy-gradient family: act greedily for a clean demo.
        dist = actor.distribution(obs_t)
        if ckpt.get("is_discrete", True):
            return int(dist.logits.argmax().item())
        return dist.mean.cpu().numpy()


def main():
    p = argparse.ArgumentParser(description="Render a trained policy.")
    p.add_argument("--run", required=True, help="run directory containing model.pt")
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--device", default="cpu")
    p.add_argument("--record", action="store_true", help="save mp4 instead of window")
    args = p.parse_args()

    ckpt = torch.load(os.path.join(args.run, "model.pt"), weights_only=False,
                      map_location=args.device)
    actor = ckpt["actor"].to(args.device)
    actor.eval()
    env_id = ckpt["env_id"]

    render_mode = "rgb_array" if args.record else "human"
    env = make_env(env_id, render_mode=render_mode)
    if args.record:
        from gymnasium.wrappers import RecordVideo
        env = RecordVideo(env, video_folder=os.path.join(args.run, "videos"),
                          episode_trigger=lambda i: True)

    returns = []
    for ep in range(args.episodes):
        obs, _ = env.reset()
        done, ep_return = False, 0.0
        while not done:
            action = select_action(ckpt, actor, obs, args.device)
            obs, reward, terminated, truncated, _ = env.step(action)
            ep_return += reward
            done = terminated or truncated
        returns.append(ep_return)
        print(f"Episode {ep + 1}: return = {ep_return:.1f}")

    env.close()
    print(f"\nMean return over {args.episodes} episodes: {np.mean(returns):.1f}")


if __name__ == "__main__":
    main()
