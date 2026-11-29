"""Tests for RewardShapingWrapper (src/reward_wrappers.py).

A scripted fake env lets us control raw reward, lives and termination exactly.
"""
import gymnasium as gym
import numpy as np
import pytest

from src.config import PenaltyConfig
from src.reward_wrappers import RewardShapingWrapper


class ScriptedEnv(gym.Env):
    """Replays a list of (raw_reward, lives, terminated, truncated) tuples."""

    observation_space = gym.spaces.Box(0, 255, (1,), np.uint8)
    action_space = gym.spaces.Discrete(4)

    def __init__(self, script, start_lives=5):
        self.script = script
        self.start_lives = start_lives

    def reset(self, *, seed=None, options=None):
        self.t = 0
        return np.zeros(1, np.uint8), {"lives": self.start_lives}

    def step(self, action):
        r, lives, term, trunc = self.script[self.t]
        self.t += 1
        return np.zeros(1, np.uint8), r, term, trunc, {"lives": lives}


PEN = PenaltyConfig(enabled=True, life_loss=-1.0, game_over=-2.0, time_step=-0.001)


def run(script, penalty, start_lives=5):
    env = RewardShapingWrapper(ScriptedEnv(script, start_lives), penalty)
    env.reset()
    out = [env.step(0) for _ in script]
    return [o[1] for o in out], [o[4] for o in out]


def test_baseline_is_sign_clip():
    rewards, _ = run([(7.0, 5, False, False), (0.0, 5, False, False), (1.0, 5, False, False)],
                     PenaltyConfig())
    assert rewards == [1.0, 0.0, 1.0]


def test_baseline_ignores_life_loss():
    rewards, _ = run([(0.0, 4, False, False)], PenaltyConfig())
    assert rewards == [0.0]


def test_penalty_applied_after_clip():
    rewards, _ = run([(7.0, 4, False, False)], PEN)
    assert rewards[0] == pytest.approx(1.0 - 0.001 - 1.0)


def test_time_penalty_every_step():
    rewards, _ = run([(0.0, 5, False, False)] * 3, PEN)
    assert rewards == pytest.approx([-0.001] * 3)


def test_game_over_penalty_only_on_last_life():
    rewards, _ = run([(0.0, 1, False, False), (0.0, 0, True, False)], PEN, start_lives=2)
    assert rewards[0] == pytest.approx(-0.001 - 1.0)
    assert rewards[1] == pytest.approx(-0.001 - 1.0 - 2.0)


def test_truncation_gets_no_game_over_penalty():
    rewards, _ = run([(0.0, 3, False, True)], PEN, start_lives=3)
    assert rewards[0] == pytest.approx(-0.001)


def test_info_keeps_raw_score_and_life_flag():
    _, infos = run([(4.0, 5, False, False), (7.0, 4, False, False)], PEN)
    assert infos[0]["raw_reward"] == 4.0
    assert infos[1]["episode_raw_score"] == 11.0
    assert infos[0]["life_lost"] is False and infos[1]["life_lost"] is True
    assert infos[1]["lives"] == 4


def test_raw_score_resets_on_reset():
    env = RewardShapingWrapper(ScriptedEnv([(4.0, 5, False, False)] * 2), PEN)
    env.reset()
    env.step(0)
    env.reset()
    _, _, _, _, info = env.step(0)
    assert info["episode_raw_score"] == 4.0
