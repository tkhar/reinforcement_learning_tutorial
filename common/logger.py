"""Lightweight logging: track episode returns vs. environment steps.

Every algorithm logs through the same Logger so that `compare.py` can overlay
their learning curves on a single, fair plot (return vs. global step).
"""
from __future__ import annotations

import csv
import json
import os
import time
from collections import deque


class Logger:
    def __init__(self, run_dir, algo, env_id):
        self.run_dir = run_dir
        os.makedirs(run_dir, exist_ok=True)
        self.algo = algo
        self.env_id = env_id
        self.csv_path = os.path.join(run_dir, "progress.csv")
        self.records = []  # (step, episode, return, length)
        self.recent = deque(maxlen=50)
        self.episode = 0
        self.start_time = time.time()
        self._last_print = 0

    def log_episode(self, step, ep_return, ep_len):
        self.episode += 1
        self.recent.append(ep_return)
        self.records.append((step, self.episode, ep_return, ep_len))

    def maybe_print(self, step, total_steps, every=5000):
        if step - self._last_print < every and step < total_steps:
            return
        self._last_print = step
        avg = sum(self.recent) / len(self.recent) if self.recent else float("nan")
        elapsed = time.time() - self.start_time
        fps = int(step / elapsed) if elapsed > 0 else 0
        print(
            f"[{self.algo:>9} | {self.env_id}] "
            f"step {step:>8}/{total_steps}  "
            f"ep {self.episode:>5}  "
            f"avg_return(50) {avg:8.1f}  "
            f"{fps:>5} fps"
        )

    def save(self, config=None):
        with open(self.csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["step", "episode", "return", "length"])
            w.writerows(self.records)
        if config is not None:
            with open(os.path.join(self.run_dir, "config.json"), "w") as f:
                json.dump(config, f, indent=2, default=str)
        print(f"Saved {len(self.records)} episodes to {self.csv_path}")
