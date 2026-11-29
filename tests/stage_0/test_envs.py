"""Tests for the shared Breakout environment factory (src/envs.py)."""
import numpy as np
import pytest

from src.config import EnvConfig, PenaltyConfig
from src.envs import make_env, make_vec_env


@pytest.fixture
def env():
    e = make_env(EnvConfig(), PenaltyConfig(), seed=0)
    yield e
    e.close()


def test_obs_shape_and_dtype(env):
    obs, _ = env.reset(seed=0)
    obs = np.asarray(obs)
    assert obs.shape == (4, 84, 84)
    assert obs.dtype == np.uint8


def test_action_meanings(env):
    assert list(env.unwrapped.get_action_meanings()) == ["NOOP", "FIRE", "RIGHT", "LEFT"]
    assert env.action_space.n == 4


def test_single_frameskip(env):
    # Exactly one 4-frame skip: the raw ALE env must not skip frames itself.
    assert env.unwrapped._frameskip == 1
    from gymnasium.wrappers import AtariPreprocessing

    w = env
    found = None
    while hasattr(w, "env"):
        if isinstance(w, AtariPreprocessing):
            found = w
            break
        w = w.env
    assert found is not None, "AtariPreprocessing wrapper missing"
    assert found.frame_skip == 4


def test_sticky_is_025(env):
    assert env.unwrapped.spec.kwargs["repeat_action_probability"] == 0.25


def test_step_returns_raw_reward_info(env):
    env.reset(seed=0)
    _, _, _, _, info = env.step(1)  # FIRE
    assert "raw_reward" in info and "lives" in info and "episode_raw_score" in info


def test_episode_cap_truncates():
    cfg = EnvConfig(max_episode_steps=20)
    e = make_env(cfg, PenaltyConfig(), seed=0)
    try:
        e.reset(seed=0)
        truncated = terminated = False
        steps = 0
        while not (truncated or terminated):
            _, _, terminated, truncated, _ = e.step(0)  # NOOP never launches the ball
            steps += 1
            assert steps <= 25, "episode cap not enforced"
        assert truncated and not terminated
    finally:
        e.close()


def test_vec_env_batch_shape():
    venv = make_vec_env(EnvConfig(), PenaltyConfig(), seed=0, num_envs=2)
    try:
        obs, _ = venv.reset(seed=0)
        assert np.asarray(obs).shape == (2, 4, 84, 84)
    finally:
        venv.close()
