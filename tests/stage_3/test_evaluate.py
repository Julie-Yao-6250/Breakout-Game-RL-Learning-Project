"""Stage 3 tests for the shared evaluation module (src/evaluate.py)."""
import pandas as pd
import torch

from src.config import EnvConfig
from src.evaluate import evaluate
from src.logger import save_checkpoint
from src.networks import ActorCritic, QNetwork

SHORT_ENV = EnvConfig(max_episode_steps=50)
COLUMNS = ["episode", "seed", "raw_score", "steps", "lives_lost", "terminated", "truncated", "cleared_board"]


def dqn_ckpt(tmp_path, always_action=None):
    net = QNetwork(4)
    if always_action is not None:                  # force one action regardless of the observation
        with torch.no_grad():
            net.head.weight.zero_()
            net.head.bias.copy_(torch.full((4,), -10.0))
            net.head.bias[always_action] = 10.0
    path = tmp_path / "dqn.pt"
    save_checkpoint(path, model=net.state_dict(), step=0)
    return path


def ppo_ckpt(tmp_path):
    path = tmp_path / "ppo.pt"
    save_checkpoint(path, model=ActorCritic(4).state_dict(), step=0)
    return path


def test_dqn_eval_columns_and_rows(tmp_path):
    df = evaluate(dqn_ckpt(tmp_path), "dqn", SHORT_ENV, n_episodes=3, seed=100, device="cpu")
    assert isinstance(df, pd.DataFrame) and list(df.columns) == COLUMNS
    assert len(df) == 3 and df["seed"].tolist() == [100, 101, 102]


def test_ppo_eval_runs(tmp_path):
    df = evaluate(ppo_ckpt(tmp_path), "ppo", SHORT_ENV, n_episodes=2, seed=100, device="cpu")
    assert list(df.columns) == COLUMNS and len(df) == 2


def test_never_firing_policy_is_truncated_not_terminated(tmp_path):
    # NOOP forever: the ball is never launched, so the episode can only end by the step cap.
    df = evaluate(dqn_ckpt(tmp_path, always_action=0), "dqn", SHORT_ENV, n_episodes=2, seed=100,
                  epsilon=0.0, device="cpu")
    assert df["truncated"].all() and not df["terminated"].any()
    # The cap counts the reset no-ops too (same as in training), so an episode lasts at most 50 agent steps.
    assert (df["steps"] <= 50).all() and (df["raw_score"] == 0).all() and (df["lives_lost"] == 0).all()


def test_evaluation_is_reproducible(tmp_path):
    ckpt = dqn_ckpt(tmp_path)
    a = evaluate(ckpt, "dqn", SHORT_ENV, n_episodes=2, seed=7, device="cpu")
    b = evaluate(ckpt, "dqn", SHORT_ENV, n_episodes=2, seed=7, device="cpu")
    pd.testing.assert_frame_equal(a, b)


def test_cleared_board_flag_threshold(tmp_path):
    df = evaluate(dqn_ckpt(tmp_path), "dqn", SHORT_ENV, n_episodes=1, seed=100, device="cpu")
    assert df["cleared_board"].tolist() == [bool(df["raw_score"].iloc[0] >= 432)]
