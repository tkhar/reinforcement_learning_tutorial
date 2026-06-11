"""Overlay the learning curves of several runs on one plot.

Examples
--------
    # Compare every run recorded for an environment:
    python compare.py --env LunarLander-v3

    # Compare specific run directories:
    python compare.py --runs runs/LunarLander-v3/ppo_seed0 runs/LunarLander-v3/dqn_seed0

The x-axis is environment steps (a fair budget for on- and off-policy methods);
the y-axis is episode return, smoothed with a moving average.
"""
from __future__ import annotations

import argparse
import csv
import glob
import os

import matplotlib.pyplot as plt
import numpy as np


def load_run(run_dir):
    csv_path = os.path.join(run_dir, "progress.csv")
    steps, returns = [], []
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            steps.append(int(row["step"]))
            returns.append(float(row["return"]))
    return np.asarray(steps), np.asarray(returns)


def moving_average(x, window):
    if len(x) < window or window <= 1:
        return x
    return np.convolve(x, np.ones(window) / window, mode="valid")


def main():
    p = argparse.ArgumentParser(description="Plot/compare RL learning curves.")
    p.add_argument("--env", default=None, help="plot all runs under runs/<env>/")
    p.add_argument("--runs", nargs="*", default=None, help="explicit run directories")
    p.add_argument("--window", type=int, default=20, help="smoothing window (episodes)")
    p.add_argument("--out", default=None, help="output image path")
    args = p.parse_args()

    if args.runs:
        run_dirs = args.runs
        title = "RL algorithm comparison"
    elif args.env:
        run_dirs = sorted(glob.glob(os.path.join("runs", args.env, "*")))
        title = f"RL algorithm comparison -- {args.env}"
    else:
        raise SystemExit("Provide --env or --runs")

    run_dirs = [d for d in run_dirs if os.path.exists(os.path.join(d, "progress.csv"))]
    if not run_dirs:
        raise SystemExit("No runs with progress.csv found.")

    plt.figure(figsize=(10, 6))
    for run_dir in run_dirs:
        steps, returns = load_run(run_dir)
        if len(returns) == 0:
            continue
        smooth = moving_average(returns, args.window)
        x = steps[len(steps) - len(smooth):]
        label = os.path.basename(run_dir)
        plt.plot(x, smooth, label=label, linewidth=2)

    plt.xlabel("Environment steps")
    plt.ylabel(f"Episode return (moving avg, w={args.window})")
    plt.title(title)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    out = args.out or (f"comparison_{args.env}.png" if args.env else "comparison.png")
    plt.savefig(out, dpi=120)
    print(f"Saved plot to {out}")


if __name__ == "__main__":
    main()
