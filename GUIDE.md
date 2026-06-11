# Reading & Running Guide

A guided tour of this codebase for learning. The `README.md` is the reference
(what exists, how to invoke it); **this document is the walkthrough** — what to
read, in what order, what to look for, and how to run experiments and interpret
the output.

---

## Part 1 — Running it

### 1.1 One-time setup

The code uses your existing `torch` / `numpy` / `pygame` / `matplotlib`. The only
extra dependency is Gymnasium + the Box2D physics engine (for `LunarLander`),
which needs the `swig` compiler at build time:

```bash
conda install -c conda-forge swig
pip install "gymnasium[box2d]"
```

Run everything from the repo root (`/Users/tharis/Documents/Learning/RL`) so the
`common`, `algos`, and `envs` packages import correctly. Use a **normal
terminal**, not a restricted/sandboxed one — PyTorch's OpenMP otherwise throws
`OMP: Error #179` about shared memory.

### 1.2 The three commands you'll use

Everything flows through three scripts:

```bash
# 1) TRAIN — produces runs/<env>/<algo>_seed<seed>/
python train.py --algo ppo --env LunarLander-v3 --steps 300000 --seed 0

# 2) COMPARE — overlay learning curves into a PNG
python compare.py --env LunarLander-v3

# 3) PLAY — render a trained agent in a window (or --record an mp4)
python play.py --run runs/LunarLander-v3/ppo_seed0 --episodes 5
```

`train.py` flags: `--algo {dqn,reinforce,a2c,ppo,sac}`, `--env <gym id>`
(defaults sensibly per algo), `--steps`, `--seed`, `--device {cpu,mps,cuda,auto}`,
`--run-name`.

### 1.3 What a run produces

Each training run writes a folder:

```
runs/<env>/<algo>_seed<seed>/
├── progress.csv     # one row per episode: step, episode, return, length
├── config.json      # the hyperparameters/seed used
└── model.pt         # the saved policy (a dict: {"algo", "actor", "env_id", ...})
```

`runs/` is git-ignored, so experiments won't clutter version control.

### 1.4 Reading the console output

During training you'll see a line like:

```
[      PPO | LunarLander-v3] step    20480/300000  ep    93  avg_return(50)   -120.4    985 fps
```

- `step` — environment steps taken / total budget. **This is the fair x-axis**
  for comparing on-policy vs off-policy methods.
- `ep` — episodes finished so far.
- `avg_return(50)` — mean episode return over the last 50 episodes. **This is the
  number to watch go up.** (LunarLander is "solved" around +200; CartPole at 500.)
- `fps` — environment steps per second.

The print cadence is defined in `Logger.maybe_print` (`common/logger.py`),
default every 5000 steps.

### 1.5 Interpreting the comparison plot

`compare.py --env <id>` loads every `progress.csv` under `runs/<id>/`, applies a
moving average (`--window`, default 20 episodes), and plots **return vs.
environment steps**. Higher and faster-rising is better; jagged or collapsing
lines indicate instability. Use `--runs <dir> <dir> ...` to compare a hand-picked
subset, or `--out <path>` to name the image.

### 1.6 A good first session (fast)

CartPole trains in seconds and is the quickest way to see the differences:

```bash
for A in dqn reinforce a2c ppo; do
  python train.py --algo $A --env CartPole-v1 --steps 50000 --seed 0
done
python compare.py --env CartPole-v1
```

Then for visuals, train on the custom car env and watch it drive:

```bash
python train.py --algo ppo --env CarNav-v0 --steps 300000
python play.py  --run runs/CarNav-v0/ppo_seed0
```

---

## Part 2 — The mental model

There are three layers. Data flows top to bottom; nothing in `common/` knows
which algorithm is using it.

```
        train.py  (CLI: pick algo + env, build run dir)
            │  dispatches to one of …
            ▼
        algos/<algo>.py   ← the only place the algorithm "lives"
            │  uses …
            ▼
        common/   networks.py · buffers.py · logger.py · utils.py
            │  interacts with …
            ▼
        a Gymnasium env   (LunarLander / CartPole / Pendulum / CarNav)
```

Two ideas unify everything:

1. **One interface.** Every environment — including the custom car — exposes
   `reset()` → `obs` and `step(action)` → `(obs, reward, terminated, truncated,
   info)`. So an algorithm written against that interface runs everywhere.
2. **The on-policy / off-policy split shows up as two buffers.** `ReplayBuffer`
   (re-sample old data many times → DQN, SAC) vs. `RolloutBuffer` (one fresh
   batch, compute advantages, discard → REINFORCE, A2C, PPO). Internalizing this
   one distinction explains most of the structural differences between the files.

---

## Part 3 — Suggested reading order

Read in this order; each step builds on the previous.

### Step 1 — `common/utils.py` (5 min)
The vocabulary. `env_dims` returns `(obs_dim, act_dim, is_discrete, act_limit)`
— this single helper is why the same algorithm code handles both discrete and
continuous action spaces. Also `make_env` and `set_seed`.

### Step 2 — `common/networks.py` (15 min)
The actors and critics, smallest first:
- `mlp(...)` — the shared layer builder.
- `QNetwork` — state → one Q-value per discrete action (DQN).
- `CategoricalActor` / `GaussianActor` — discrete vs. continuous **stochastic**
  policies for the policy-gradient family. Note `GaussianActor` uses a single
  state-independent `log_std` parameter (the standard, stable choice for PPO/A2C).
- `VCritic` — the V(s) baseline.
- `SquashedGaussianActor` — SAC's policy. **Spend time here:** the `rsample()`
  is the reparameterization trick, and the `softplus` line is the tanh-squashing
  log-prob correction. This is the most subtle network in the repo.
- `ContinuousQ` — SAC's Q(s, a).

### Step 3 — `common/buffers.py` (20 min)
The heart of the on/off-policy distinction.
- `ReplayBuffer` — a ring buffer; `add` overwrites oldest, `sample` draws a random
  minibatch. That random re-sampling of stale data **is** off-policy learning.
- `discount_cumsum` — the backwards discounted sum used for returns and GAE.
- `RolloutBuffer` — collects a fixed on-policy batch. The key method is
  `finish_path(last_val)`: it computes **GAE-λ advantages** and **reward-to-go
  returns** for the segment that just ended. Read the `deltas` line and connect
  it to the TD-error formula δ_t = r_t + γV(s_{t+1}) − V(s_t).

### Step 4 — `common/logger.py` (2 min)
Trivial but worth knowing: `log_episode` appends a row; `save` writes the CSV that
`compare.py` reads. This is the shared measurement so comparisons are fair.

### Step 5 — the algorithms, easy → hard
Read each `algos/*.py` top docstring first (it states the family and the one idea
the file demonstrates), then the `train(...)` loop. Suggested order:

1. **`reinforce.py`** — the simplest gradient. Collect *whole episodes*, compute
   Monte Carlo reward-to-go, subtract a baseline, take one gradient step. No
   bootstrapping anywhere.
2. **`dqn.py`** — the simplest value method. ε-greedy action, push to replay,
   sample a batch, regress Q toward `r + γ·max Q_target`. Note the target network
   and the `double_dqn` action-selection trick.
3. **`a2c.py`** — bridges the two. Collect just `n_steps`, **bootstrap** with the
   critic, compute n-step returns *backwards*, one update. Compare its return
   computation directly against REINFORCE's Monte Carlo one.
4. **`ppo.py`** — A2C + sample reuse done safely. Same rollout idea, but uses
   `RolloutBuffer`'s GAE, then does **multiple epochs over minibatches** with the
   **importance ratio** `exp(logp - logp_old)` and the **clip**. The `target_kl`
   early-stop is the trust-region guardrail.
5. **`sac.py`** — the most moving parts. Same replay machinery as DQN, but: twin
   critics with a `min`, an entropy term `- α·logp` in both the critic target and
   the actor loss, **polyak** target updates, and **automatic α tuning**.

### Step 6 — `envs/car_nav.py` (15 min)
Read this to see what implementing the Gymnasium contract actually requires:
`__init__` (defines `action_space` / `observation_space`), `reset`, `step`
(dynamics + reward + termination), and `_render_frame` (the pygame drawing).
`_cast_rays` is the rangefinder sensor. `envs/__init__.py` registers the two ids.

---

## Part 4 — How to read a `train(...)` loop

Every algorithm's `train` has the same skeleton. Once you see it once, you can
read any of them fast:

```text
1. set_seed; make_env; env_dims  -> obs_dim, act_dim, is_discrete, act_limit
2. build networks + optimizers + buffer + Logger
3. loop until total_steps:
     COLLECT experience  (act in env, store transitions)
     LEARN               (sample/iterate, compute loss, step optimizer)
     logger.log_episode / logger.maybe_print
4. logger.save(config); torch.save(model.pt)
```

What differs between algorithms is **only** the COLLECT and LEARN blocks:

| File | COLLECT | LEARN |
|------|---------|-------|
| `reinforce` | full episodes until `steps_per_batch` | 1 policy step on MC returns − baseline |
| `dqn` | 1 step, push to replay | sample minibatch, TD regression, periodic target sync |
| `a2c` | `n_steps` transitions | 1 step on n-step bootstrapped advantage |
| `ppo` | `steps_per_batch` into RolloutBuffer | `epochs` × minibatches, clipped ratio |
| `sac` | 1 step, push to replay | sample minibatch, twin-Q + actor + α + polyak |

A useful exercise: open `a2c.py` and `ppo.py` side by side and find the three
concrete differences (buffer used, number of update passes, presence of the clip).

---

## Part 5 — Where the hyperparameters live

There is **no global config file**. Each algorithm's tunables are the keyword
arguments of its `train(...)` function (e.g. `clip_ratio`, `n_steps`,
`buffer_size`, `polyak`). `train.py` only passes the common ones
(`env_id, run_dir, seed, total_steps, device`); to change an algorithm-specific
value, edit the default in that algo's `train` signature, or call the `train`
function directly from a small Python script. This keeps each file readable as a
self-contained reference.

---

## Part 6 — Experiments to run (and what to look for)

Each of these is a one- or two-line change that makes a concept visible in the
comparison plot.

- **On- vs off-policy sample efficiency.** Train PPO and SAC on
  `LunarLanderContinuous-v3` for the same `--steps`. SAC (off-policy, reuses data)
  should reach a given return in fewer environment steps.
- **The A2C n-step knob.** Edit `n_steps` in `algos/a2c.py` (try 1, 8, 32).
  n=1 is high-bias/low-variance TD; large n approaches Monte Carlo. Watch the
  curve's smoothness vs. speed change.
- **PPO's clip is load-bearing.** Set `clip_ratio=1.0` (effectively off) and
  watch training become unstable — that's the trust region's job made visible.
- **REINFORCE variance.** Train with `use_baseline=False` vs `True`; the baseline
  version should be noticeably less noisy.
- **SAC temperature.** α controls the entropy/exploration trade-off; it's
  auto-tuned by default. Force a fixed large vs. small `log_alpha` to feel the
  effect.

---

## Part 7 — Extending the lab

- **New environment:** any Gymnasium id works directly via `--env`. For a custom
  one, copy the pattern in `envs/car_nav.py` and register it in `envs/__init__.py`.
- **New algorithm:** add `algos/myalgo.py` exposing
  `train(env_id, run_dir, seed, total_steps, device, ...)` that logs through
  `Logger` and saves a `model.pt`; then add it to the `ALGOS` dict in `train.py`.
  Reuse `common/` for networks and buffers.
- **Reproducibility:** every run records `config.json`; pass different `--seed`
  values and average curves to separate signal from noise.

---

## Quick reference

| I want to … | Do this |
|-------------|---------|
| Train | `python train.py --algo <a> --env <id> --steps <n>` |
| Compare all runs on an env | `python compare.py --env <id>` |
| Compare specific runs | `python compare.py --runs runs/.../a runs/.../b` |
| Watch an agent | `python play.py --run runs/<id>/<run>` |
| Record a video | `python play.py --run runs/<id>/<run> --record` |
| Change a hyperparameter | edit the `train(...)` defaults in `algos/<a>.py` |
| Custom car task | edit constants atop `envs/car_nav.py` |
