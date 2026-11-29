"""Reward clipping and optional penalties for Atari Breakout."""

import gymnasium as gym
import numpy as np

from .config import PenaltyConfig


class RewardShapingWrapper(gym.Wrapper):
    """Clip Atari rewards and optionally penalize time and lost lives."""

    def __init__(self, env: gym.Env, penalty: PenaltyConfig):
        super().__init__(env)
        self.penalty = penalty
        self.previous_lives = 0
        self.episode_raw_score = 0.0

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        self.previous_lives = int(info["lives"])
        self.episode_raw_score = 0.0
        return observation, info

    def step(self, action):
        observation, raw, terminated, truncated, info = self.env.step(action)

        raw = float(raw)
        lives = int(info["lives"])
        life_lost = bool(lives < self.previous_lives)
        reward = float(np.sign(raw))

        if self.penalty.enabled:
            reward += self.penalty.time_step
            if life_lost:
                reward += self.penalty.life_loss
            if terminated and lives == 0:
                reward += self.penalty.game_over

        self.previous_lives = lives
        self.episode_raw_score += raw

        # Copy the mapping so the wrapper does not mutate the inner env's info.
        info = dict(info)
        info.update(
            raw_reward=raw,
            lives=lives,
            life_lost=life_lost,
            episode_raw_score=self.episode_raw_score,
        )
        return observation, reward, terminated, truncated, info
