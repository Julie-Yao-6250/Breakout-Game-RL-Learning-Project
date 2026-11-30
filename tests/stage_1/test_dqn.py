"""Stage 1 tests for the DQN training loop (src/dqn.py)."""
import csv

import pytest
import torch

from src.config import DQNConfig, EnvConfig, PenaltyConfig
from src.dqn import compute_td_target, linear_epsilon, train_dqn
from src.logger import load_checkpoint


# ---------------------------------------------------------------- TD target (Lecture 10)

def test_td_target_matches_slide_example():
    # L10 slide 24: R = 1, gamma = 0.99, q(S', .; w-) = [2.0, 3.5]  ->  y = 1 + 0.99 * 3.5 = 4.465
    y = compute_td_target(torch.tensor([1.0]), torch.tensor([[2.0, 3.5]]), torch.tensor([0.0]), gamma=0.99)
    assert y.item() == pytest.approx(4.465)


def test_td_target_terminal_no_bootstrap():
    y = compute_td_target(torch.tensor([1.0]), torch.tensor([[2.0, 3.5]]), torch.tensor([1.0]), gamma=0.99)
    assert y.item() == pytest.approx(1.0)


def test_double_dqn_target_matches_slide_example():
    # L10 slide 29: online net picks argmax of [3.1, 2.9] -> action 0; target net evaluates it: 1 + 0.99 * 2.0 = 2.98
    y = compute_td_target(torch.tensor([1.0]), torch.tensor([[2.0, 3.5]]), torch.tensor([0.0]), gamma=0.99,
                          next_q_online=torch.tensor([[3.1, 2.9]]))
    assert y.item() == pytest.approx(2.98)


def test_td_target_is_batched():
    y = compute_td_target(torch.tensor([0.0, 1.0]), torch.tensor([[1.0, 2.0], [5.0, 4.0]]),
                          torch.tensor([0.0, 1.0]), gamma=0.5)
    assert torch.allclose(y, torch.tensor([1.0, 1.0]))


# ---------------------------------------------------------------- exploration schedule

def test_epsilon_schedule():
    cfg = DQNConfig(total_steps=1000, eps_start=1.0, eps_end=0.01, eps_fraction=0.1)
    assert linear_epsilon(0, cfg) == pytest.approx(1.0)
    assert linear_epsilon(50, cfg) == pytest.approx(0.505)
    assert linear_epsilon(100, cfg) == pytest.approx(0.01)
    assert linear_epsilon(900, cfg) == pytest.approx(0.01)


def test_default_config_matches_plan():
    cfg = DQNConfig()
    assert (cfg.total_steps, cfg.lr, cfg.gamma, cfg.buffer_size, cfg.batch_size) == (2_000_000, 1e-4, 0.99, 100_000, 32)
    assert (cfg.learning_starts, cfg.train_freq, cfg.target_update) == (80_000, 4, 1_000)
    assert (cfg.eps_start, cfg.eps_end, cfg.eps_fraction, cfg.double_dqn) == (1.0, 0.01, 0.10, False)


# ---------------------------------------------------------------- training loop (CPU smoke tests)

def tiny_cfg(total_steps):
    return DQNConfig(total_steps=total_steps, buffer_size=500, learning_starts=100, train_freq=4,
                     target_update=50, batch_size=8, checkpoint_every=100)


SHORT_ENV = EnvConfig(max_episode_steps=60)   # forces several (truncated) episodes in a short run


def read_log(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def test_smoke_train_writes_log_and_checkpoint(tmp_path):
    final = train_dqn(SHORT_ENV, PenaltyConfig(), tiny_cfg(300), seed=0, out_dir=tmp_path, device="cpu")
    assert final.exists() and (tmp_path / "latest.pt").exists()
    rows = read_log(tmp_path / "train_log.csv")
    assert len(rows) >= 3
    expected = {"step", "episode", "episode_raw_score", "episode_len", "lives_lost",
                "terminated", "epsilon", "loss", "mean_q", "wall_time_s", "steps_per_s"}
    assert expected <= set(rows[0])
    assert load_checkpoint(final)["step"] == 300


def test_episode_rows_report_truncation(tmp_path):
    train_dqn(SHORT_ENV, PenaltyConfig(), tiny_cfg(200), seed=0, out_dir=tmp_path, device="cpu")
    rows = read_log(tmp_path / "train_log.csv")
    assert all(int(r["episode_len"]) <= 60 for r in rows)
    assert any(r["terminated"] == "False" for r in rows)     # step-capped episodes are not game overs


def test_resume_continues_step_count(tmp_path):
    train_dqn(SHORT_ENV, PenaltyConfig(), tiny_cfg(200), seed=0, out_dir=tmp_path, device="cpu")
    final = train_dqn(SHORT_ENV, PenaltyConfig(), tiny_cfg(400), seed=0, out_dir=tmp_path, device="cpu")
    assert load_checkpoint(final)["step"] == 400
    steps = [int(r["step"]) for r in read_log(tmp_path / "train_log.csv")]
    assert steps == sorted(steps) and steps[-1] > 200        # log continues instead of restarting at 0


def test_callback_receives_episode_rows(tmp_path):
    seen = []
    train_dqn(SHORT_ENV, PenaltyConfig(), tiny_cfg(200), seed=0, out_dir=tmp_path, device="cpu",
              on_episode=seen.append)
    assert len(seen) >= 2 and "episode_raw_score" in seen[0]
