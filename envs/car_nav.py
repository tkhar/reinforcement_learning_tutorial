"""A custom 2D car-navigation environment in the Gymnasium API.

The agent drives a car from a start position to a goal while avoiding circular
obstacles inside a walled arena. Because it implements the standard
`reset()` / `step()` interface, every algorithm in this repo (DQN, REINFORCE,
A2C, PPO, SAC) runs on it with no changes -- that's the whole point.

Two flavors are registered (see envs/__init__.py):
  * CarNav-v0            -> 5 discrete actions  (good for DQN and the PG family)
  * CarNavContinuous-v0  -> [steer, throttle]   (good for SAC and the PG family)

Observation (16 dims, all roughly in [-1, 1]):
    [x, y, cos(heading), sin(heading), speed,
     goal_dir_x, goal_dir_y, goal_distance,
     8 rangefinder readings to the nearest obstacle/wall]

Reward:
    + progress toward the goal (shaping)   - small time penalty per step
    + large bonus for reaching the goal     - penalty for crashing
"""
from __future__ import annotations

import math

import gymnasium as gym
import numpy as np
from gymnasium import spaces

# --- world / dynamics constants (world is the unit square [0, 1] x [0, 1]) ---
TURN_RATE = 0.12      # radians per step at full steering
ACCEL = 0.0015        # speed change per step at full throttle
MAX_SPEED = 0.025     # world units per step
FRICTION = 0.05       # fractional speed loss per step
CAR_R = 0.025         # car collision radius
GOAL_R = 0.05         # goal capture radius
N_RAYS = 8            # rangefinder beams
MAX_RAY = 0.35        # rangefinder maximum range

# Fixed, solvable layout: start bottom-left, goal top-right, obstacles between.
START = np.array([0.12, 0.12], dtype=np.float32)
GOAL = np.array([0.88, 0.88], dtype=np.float32)
OBSTACLES = np.array([
    [0.50, 0.50, 0.12],
    [0.30, 0.65, 0.08],
    [0.70, 0.35, 0.08],
    [0.32, 0.30, 0.06],
    [0.68, 0.70, 0.06],
], dtype=np.float32)  # rows of (x, y, radius)

# Discrete action -> (steering, throttle).
DISCRETE_ACTIONS = {
    0: (0.0, 0.0),    # coast
    1: (0.0, 1.0),    # forward
    2: (0.0, -1.0),   # reverse / brake
    3: (-1.0, 0.5),   # steer left + forward
    4: (1.0, 0.5),    # steer right + forward
}


class CarNavEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    def __init__(self, continuous=True, render_mode=None, max_steps=400):
        super().__init__()
        self.continuous = continuous
        self.render_mode = render_mode
        self.max_steps = max_steps

        if continuous:
            self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        else:
            self.action_space = spaces.Discrete(len(DISCRETE_ACTIONS))

        high = np.array(
            [1, 1, 1, 1, 1, 1, 1, 1.5] + [1.0] * N_RAYS, dtype=np.float32
        )
        low = np.array(
            [0, 0, -1, -1, -1, -1, -1, 0] + [0.0] * N_RAYS, dtype=np.float32
        )
        self.observation_space = spaces.Box(low, high, dtype=np.float32)

        self.pos = START.copy()
        self.heading = 0.0
        self.speed = 0.0
        self.steps = 0
        self.prev_dist = 0.0

        # Rendering handles (created lazily).
        self.window = None
        self.clock = None
        self.screen_size = 600

    # ----------------------------------------------------------------- core --
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.pos = START.copy()
        # Small random heading so the policy can't memorize a single trajectory.
        self.heading = float(self.np_random.uniform(0, 2 * math.pi))
        self.speed = 0.0
        self.steps = 0
        self.prev_dist = float(np.linalg.norm(GOAL - self.pos))
        obs = self._get_obs()
        if self.render_mode == "human":
            self._render_frame()
        return obs, {}

    def step(self, action):
        if self.continuous:
            steer, throttle = float(action[0]), float(action[1])
            steer = np.clip(steer, -1, 1)
            throttle = np.clip(throttle, -1, 1)
        else:
            steer, throttle = DISCRETE_ACTIONS[int(action)]

        # Kinematic update.
        self.heading = (self.heading + steer * TURN_RATE) % (2 * math.pi)
        self.speed += throttle * ACCEL
        self.speed *= (1.0 - FRICTION)
        self.speed = float(np.clip(self.speed, -0.5 * MAX_SPEED, MAX_SPEED))
        self.pos = self.pos + self.speed * np.array(
            [math.cos(self.heading), math.sin(self.heading)], dtype=np.float32
        )
        self.steps += 1

        dist = float(np.linalg.norm(GOAL - self.pos))
        reward = 20.0 * (self.prev_dist - dist) - 0.02
        self.prev_dist = dist

        terminated = False
        out_of_bounds = (self.pos < 0).any() or (self.pos > 1).any()
        hit_obstacle = self._collides()
        if out_of_bounds or hit_obstacle:
            reward -= 15.0
            terminated = True
        elif dist < GOAL_R + CAR_R:
            reward += 20.0
            terminated = True

        truncated = self.steps >= self.max_steps
        self.pos = np.clip(self.pos, 0.0, 1.0)

        obs = self._get_obs()
        if self.render_mode == "human":
            self._render_frame()
        return obs, reward, terminated, truncated, {}

    # --------------------------------------------------------------- helpers --
    def _collides(self):
        for ox, oy, orad in OBSTACLES:
            if np.linalg.norm(self.pos - np.array([ox, oy])) < orad + CAR_R:
                return True
        return False

    def _get_obs(self):
        to_goal = GOAL - self.pos
        dist = float(np.linalg.norm(to_goal))
        goal_dir = to_goal / (dist + 1e-8)
        rays = self._cast_rays()
        return np.array(
            [
                self.pos[0], self.pos[1],
                math.cos(self.heading), math.sin(self.heading),
                self.speed / MAX_SPEED,
                goal_dir[0], goal_dir[1], dist,
                *rays,
            ],
            dtype=np.float32,
        )

    def _cast_rays(self):
        """Return N_RAYS normalized distances to the nearest obstacle/wall."""
        rays = np.ones(N_RAYS, dtype=np.float32)
        for i in range(N_RAYS):
            ang = self.heading + (2 * math.pi * i / N_RAYS)
            d = np.array([math.cos(ang), math.sin(ang)], dtype=np.float32)
            t = self._ray_to_wall(d)
            for ox, oy, orad in OBSTACLES:
                t = min(t, self._ray_to_circle(d, np.array([ox, oy]), orad))
            rays[i] = min(t, MAX_RAY) / MAX_RAY
        return rays

    def _ray_to_wall(self, d):
        ts = []
        for axis in (0, 1):
            if d[axis] > 1e-8:
                ts.append((1.0 - self.pos[axis]) / d[axis])
            elif d[axis] < -1e-8:
                ts.append((0.0 - self.pos[axis]) / d[axis])
        return min([t for t in ts if t > 0], default=MAX_RAY)

    def _ray_to_circle(self, d, center, radius):
        oc = self.pos - center
        b = 2.0 * float(np.dot(d, oc))
        c = float(np.dot(oc, oc)) - radius * radius
        disc = b * b - 4 * c
        if disc < 0:
            return MAX_RAY
        t = (-b - math.sqrt(disc)) / 2.0
        return t if t > 0 else MAX_RAY

    # ------------------------------------------------------------- rendering --
    def render(self):
        if self.render_mode == "rgb_array":
            return self._render_frame()

    def _render_frame(self):
        import pygame

        s = self.screen_size
        if self.window is None:
            pygame.init()
            if self.render_mode == "human":
                pygame.display.init()
                pygame.display.set_caption("CarNav")
                self.window = pygame.display.set_mode((s, s))
            else:
                self.window = pygame.Surface((s, s))
            self.clock = pygame.time.Clock()

        canvas = pygame.Surface((s, s))
        canvas.fill((245, 245, 248))

        def to_px(p):
            # Flip y so the origin is at the bottom-left like a math plot.
            return int(p[0] * s), int((1.0 - p[1]) * s)

        # Obstacles.
        for ox, oy, orad in OBSTACLES:
            pygame.draw.circle(canvas, (210, 80, 80), to_px((ox, oy)), int(orad * s))
        # Goal.
        pygame.draw.circle(canvas, (70, 190, 110), to_px(GOAL), int(GOAL_R * s))
        pygame.draw.circle(canvas, (40, 140, 80), to_px(GOAL), int(GOAL_R * s), 3)

        # Rangefinder beams (faint), for intuition about what the agent senses.
        for i in range(N_RAYS):
            ang = self.heading + (2 * math.pi * i / N_RAYS)
            d = np.array([math.cos(ang), math.sin(ang)])
            t = self._ray_to_wall(d)
            for ox, oy, orad in OBSTACLES:
                t = min(t, self._ray_to_circle(d, np.array([ox, oy]), orad))
            t = min(t, MAX_RAY)
            end = self.pos + d * t
            pygame.draw.line(canvas, (200, 200, 210), to_px(self.pos), to_px(end), 1)

        # Car as a triangle pointing along its heading.
        cx, cy = to_px(self.pos)
        L = CAR_R * s * 1.6
        h = self.heading
        nose = (cx + L * math.cos(h), cy - L * math.sin(h))
        left = (cx + L * math.cos(h + 2.5), cy - L * math.sin(h + 2.5))
        right = (cx + L * math.cos(h - 2.5), cy - L * math.sin(h - 2.5))
        pygame.draw.polygon(canvas, (40, 90, 200), [nose, left, right])

        self.window.blit(canvas, (0, 0))
        if self.render_mode == "human":
            pygame.event.pump()
            pygame.display.flip()
            self.clock.tick(self.metadata["render_fps"])
            return None
        return np.transpose(
            np.array(pygame.surfarray.pixels3d(canvas)), axes=(1, 0, 2)
        )

    def close(self):
        if self.window is not None:
            import pygame

            if self.render_mode == "human":
                pygame.display.quit()
            pygame.quit()
            self.window = None
