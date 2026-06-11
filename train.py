"""Unified entry point: train any algorithm on any Gymnasium environment.

Examples
--------
    python train.py --algo ppo  --env LunarLander-v3            --steps 300000
    python train.py --algo dqn  --env LunarLander-v3            --steps 200000
    python train.py --algo sac  --env LunarLanderContinuous-v3  --steps 200000
    python train.py --algo a2c  --env CartPole-v1               --steps 100000

Every run writes `runs/<env>/<algo>_seed<seed>/progress.csv` (+ model.pt),
which `compare.py` then overlays into a single learning-curve plot.
"""
from __future__ import annotations

import argparse
import os

from algos import a2c, dqn, ppo, reinforce, sac
import envs  # noqa: F401  (registers CarNav-v0 / CarNavContinuous-v0)

ALGOS = {
    "dqn": dqn.train,
    "reinforce": reinforce.train,
    "a2c": a2c.train,
    "ppo": ppo.train,
    "sac": sac.train,
}

# Sensible default environment for each algorithm given its action-space needs.
DEFAULT_ENV = {
    "dqn": "LunarLander-v3",
    "reinforce": "LunarLander-v3",
    "a2c": "LunarLander-v3",
    "ppo": "LunarLander-v3",
    "sac": "LunarLanderContinuous-v3",
}


def main():
    p = argparse.ArgumentParser(description="Train an RL algorithm.")
    p.add_argument("--algo", required=True, choices=list(ALGOS))
    p.add_argument("--env", default=None, help="Gymnasium env id (defaults per algo)")
    p.add_argument("--steps", type=int, default=200_000, help="total env steps")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu", help="cpu | cuda | mps | auto")
    p.add_argument("--run-name", default=None, help="override run directory name")
    args = p.parse_args()

    env_id = args.env or DEFAULT_ENV[args.algo]
    run_name = args.run_name or f"{args.algo}_seed{args.seed}"
    run_dir = os.path.join("runs", env_id, run_name)

    print(f"Training {args.algo.upper()} on {env_id} for {args.steps} steps "
          f"(seed={args.seed}, device={args.device})")
    print(f"  -> logging to {run_dir}\n")

    ALGOS[args.algo](
        env_id=env_id,
        run_dir=run_dir,
        seed=args.seed,
        total_steps=args.steps,
        device=args.device,
    )


if __name__ == "__main__":
    main()
