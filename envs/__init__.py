"""Register the custom environments with Gymnasium.

Importing this package (``import envs``) makes the ids below available to
``gym.make`` -- train.py and play.py both do this import.
"""
from gymnasium.envs.registration import register

from envs.car_nav import CarNavEnv  # noqa: F401

register(
    id="CarNav-v0",
    entry_point="envs.car_nav:CarNavEnv",
    kwargs={"continuous": False},
    max_episode_steps=400,
)

register(
    id="CarNavContinuous-v0",
    entry_point="envs.car_nav:CarNavEnv",
    kwargs={"continuous": True},
    max_episode_steps=400,
)
