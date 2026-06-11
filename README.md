# RL Lab — one setup, five algorithms, side-by-side

A small, readable reinforcement-learning playground for *comparing* the core
algorithms you've studied. Every algorithm implements the **same Gymnasium
interface**, shares the **same network/buffer/logging code**, and is trained
through the **same CLI**, so differences in the learning curves come from the
algorithms themselves — not the plumbing.

It runs on standard Gymnasium benchmarks (e.g. `LunarLander`) *and* on a custom
2D **car-navigation** environment built with `pygame`, so you get satisfying
visuals of an agent learning to steer to a goal while dodging obstacles.

---

## The algorithm map

The single most important thing to internalize is how the action space splits
the roster, and which design choice each algorithm is really about:

| Algorithm   | On/Off-policy | Action space        | The idea it showcases                                   |
|-------------|---------------|---------------------|---------------------------------------------------------|
| **DQN**     | Off-policy    | Discrete only       | Replay buffer, target network, TD(0), ε-greedy, double-Q |
| **REINFORCE** | On-policy   | Discrete/Continuous | Monte Carlo policy gradient + value baseline            |
| **A2C**     | On-policy     | Discrete/Continuous | n-step returns, bootstrapped advantage, one step/rollout |
| **PPO**     | On-policy     | Discrete/Continuous | Importance sampling + clipped objective + GAE + epochs   |
| **SAC**     | Off-policy    | Continuous only     | Max-entropy, twin critics, reparam trick, auto-α         |

`DQN` needs *discrete* actions; `SAC` needs *continuous* actions. That's why we
use environments that come in **both flavors** (`LunarLander-v3` /
`LunarLanderContinuous-v3`, and `CarNav-v0` / `CarNavContinuous-v0`) — so the
whole roster can be exercised on the same task.

---

## Project layout

```
RL/
├── common/
│   ├── networks.py     # MLP, Q-net, categorical/Gaussian/squashed actors, critics
│   ├── buffers.py      # ReplayBuffer (off-policy) + RolloutBuffer with GAE (on-policy)
│   ├── logger.py       # episode-return logging -> progress.csv
│   └── utils.py        # seeding, env creation, action-space introspection
├── algos/
│   ├── dqn.py          # each file is a self-contained, readable training loop
│   ├── reinforce.py
│   ├── a2c.py
│   ├── ppo.py
│   └── sac.py
├── envs/
│   ├── car_nav.py      # custom 2D car-navigation Gymnasium env (pygame visuals)
│   └── __init__.py     # registers CarNav-v0 / CarNavContinuous-v0
├── train.py            # unified CLI:  python train.py --algo ppo --env ...
├── compare.py          # overlay learning curves from several runs
├── play.py             # render a trained agent (this is where the visuals are)
└── requirements.txt
```

Each `algos/*.py` is deliberately standalone (its own loop, its own update),
with a docstring explaining the concept and inline comments on the tricky parts.
Read them top to bottom as study notes.

---

## Setup

You already have `torch`, `numpy`, `pygame`, `matplotlib`. The one extra piece is
Gymnasium with the Box2D physics engine (needed for `LunarLander`), which needs
`swig` at build time:

```bash
conda install -c conda-forge swig      # provides the swig compiler
pip install "gymnasium[box2d]"
```

(Or just `pip install -r requirements.txt` once `swig` is available.)

---

## Quickstart

Train one algorithm:

```bash
python train.py --algo ppo --env LunarLander-v3 --steps 300000 --seed 0
python train.py --algo dqn --env LunarLander-v3 --steps 200000 --seed 0
python train.py --algo sac --env LunarLanderContinuous-v3 --steps 200000
```

Each run writes `runs/<env>/<algo>_seed<seed>/{progress.csv, model.pt, config.json}`.

Compare everything trained on an environment:

```bash
python compare.py --env LunarLander-v3        # -> comparison_LunarLander-v3.png
```

Watch a trained agent (the visual payoff):

```bash
python play.py --run runs/LunarLander-v3/ppo_seed0 --episodes 5
python play.py --run runs/CarNavContinuous-v0/sac_seed0 --record   # save mp4
```

---

## The custom car-navigation environment

`CarNav-v0` (5 discrete actions) and `CarNavContinuous-v0` (`[steer, throttle]`)
drop a car in a walled arena and reward it for driving to the green goal while
avoiding the red obstacles. The 16-dim observation includes the car's pose,
velocity, the direction/distance to the goal, and **8 rangefinder beams** (drawn
faintly in the render) that sense nearby obstacles and walls.

Because it's a normal Gymnasium env, train any algorithm on it:

```bash
python train.py --algo ppo --env CarNav-v0           --steps 300000
python train.py --algo sac --env CarNavContinuous-v0 --steps 200000
python play.py  --run runs/CarNav-v0/ppo_seed0
```

Reward = progress toward the goal − a small time penalty, + a bonus for reaching
the goal, − a penalty for crashing. Tweak the constants at the top of
`envs/car_nav.py` (obstacle layout, speeds, sensor range) to design your own
tasks.

---

## A suggested study path

1. **CartPole first (seconds to train).** Run all four discrete algorithms on
   `CartPole-v1` and `compare.py` them. Watch DQN vs PPO vs A2C vs REINFORCE
   converge at very different speeds and stabilities.
2. **LunarLander (the real comparison).** Run DQN / REINFORCE / A2C / PPO on
   `LunarLander-v3` and SAC on `LunarLanderContinuous-v3`. This is the
   apples-to-apples plot of the whole roster.
3. **Read the code while curves train.** Open each `algos/*.py` and map the
   comments back to the theory (TD targets, GAE, the clip, the entropy term).
4. **Then make it visual.** Train PPO/SAC on the car environment and `play.py`
   the result.

### Experiments worth running
- **On- vs off-policy sample efficiency:** plot return vs *environment steps* for
  PPO (on-policy) vs SAC/DQN (off-policy) on the same task.
- **n-step knob in A2C:** change `n_steps` (1 → 32) and watch the bias/variance
  trade-off in the learning curve.
- **PPO clipping:** set `clip_ratio` large (e.g. 1.0) to effectively disable the
  trust region and watch training destabilize.
- **REINFORCE baseline:** train with `use_baseline=False` and compare variance.
- **SAC temperature:** the auto-tuned `alpha` controls exploration; try a fixed
  large vs small value.

(Algorithm hyperparameters live as keyword arguments at the top of each
`algos/*.py` `train(...)` function.)

---

## Notes

- Default device is `cpu` (these MLPs are tiny; CPU is usually fastest). Pass
  `--device mps` or `--device cuda` to override.
- On macOS, if you hit an `OMP: Error #179` about shared memory, it's an OpenMP
  sandbox issue — run in a normal terminal.
