"""Stage 2 tests for the PPO training loop (src/ppo.py)."""
import csv

import gymnasium as gym
import pytest
import torch

from src.config import EnvConfig, PenaltyConfig, PPOConfig
from src.envs import make_vec_env
from src.logger import load_checkpoint
from src.ppo import bootstrap_truncated_rewards, clipped_surrogate, compute_gae, train_ppo


# ---------------------------------------------------------------- configuration

def test_default_config_matches_plan():
    c = PPOConfig()
    assert (c.total_steps, c.num_envs, c.num_steps, c.lr, c.anneal_lr) == (2_000_000, 8, 128, 2.5e-4, True)
    assert (c.gamma, c.gae_lambda, c.num_minibatches, c.update_epochs) == (0.99, 0.95, 4, 4)
    assert (c.clip_coef, c.ent_coef, c.vf_coef, c.max_grad_norm, c.norm_adv) == (0.1, 0.01, 0.5, 0.5, True)


def test_vec_env_same_step_autoreset():
    venv = make_vec_env(EnvConfig(), PenaltyConfig(), seed=0, num_envs=2,
                        autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)
    try:
        assert venv.metadata["autoreset_mode"] == gym.vector.AutoresetMode.SAME_STEP
    finally:
        venv.close()


# ---------------------------------------------------------------- GAE (Lecture 12)

def test_gae_matches_hand_computation():
    # gamma=0.99, lambda=0.95; episode ends at t=2, so next_value (9.0) must be ignored.
    # d2 = 0.7; d1 = -0.103; d0 = 0.896
    # A2 = 0.7; A1 = -0.103 + 0.9405*0.7 = 0.55535; A0 = 0.896 + 0.9405*0.55535 = 1.418306675
    adv, ret = compute_gae(rewards=torch.tensor([[1.0], [0.0], [1.0]]),
                           values=torch.tensor([[0.5], [0.4], [0.3]]),
                           dones=torch.tensor([[0.0], [0.0], [1.0]]),
                           next_value=torch.tensor([9.0]), gamma=0.99, gae_lambda=0.95)
    assert adv.squeeze(1).tolist() == pytest.approx([1.418306675, 0.55535, 0.7])
    assert ret.squeeze(1).tolist() == pytest.approx([1.918306675, 0.95535, 1.0])


def test_gae_bootstraps_at_rollout_end():
    adv, _ = compute_gae(torch.tensor([[0.0]]), torch.tensor([[1.0]]), torch.tensor([[0.0]]),
                         torch.tensor([2.0]), gamma=0.99, gae_lambda=0.95)
    assert adv.item() == pytest.approx(0.99 * 2.0 - 1.0)


def test_gae_episode_end_cuts_credit():
    adv, _ = compute_gae(torch.tensor([[0.0], [0.0]]), torch.tensor([[0.0], [0.0]]),
                         torch.tensor([[1.0], [0.0]]), torch.tensor([10.0]), gamma=0.99, gae_lambda=0.95)
    assert adv.squeeze(1).tolist() == pytest.approx([0.0, 9.9])


def test_gae_is_per_env():
    adv, _ = compute_gae(torch.tensor([[1.0, 0.0]]), torch.tensor([[0.0, 0.0]]), torch.tensor([[1.0, 0.0]]),
                         torch.tensor([0.0, 3.0]), gamma=0.5, gae_lambda=0.95)
    assert adv.squeeze(0).tolist() == pytest.approx([1.0, 1.5])


def test_truncation_bootstraps_with_final_value():
    # A truncated episode still has value: add gamma * V(final observation) to its last reward.
    r = bootstrap_truncated_rewards(torch.tensor([1.0, 1.0]), truncated=torch.tensor([0.0, 1.0]),
                                    final_values=torch.tensor([5.0, 5.0]), gamma=0.99)
    assert r.tolist() == pytest.approx([1.0, 1.0 + 0.99 * 5.0])


# ---------------------------------------------------------------- clipped objective (Lecture 13)

def test_clipped_surrogate_matches_slide_table():
    # L13 slide 13: rows (ratio, A) -> min(ratio*A, clip(ratio, 0.8, 1.2)*A)
    ratio = torch.tensor([1.40, 1.10, 0.70, 1.40])
    adv = torch.tensor([2.0, 2.0, -2.0, -2.0])
    assert clipped_surrogate(ratio, adv, clip_coef=0.2).tolist() == pytest.approx([2.4, 2.2, -1.6, -2.8])


def test_clipped_rows_give_no_gradient():
    ratio = torch.tensor([1.40, 1.10, 0.70, 1.40], requires_grad=True)
    clipped_surrogate(ratio, torch.tensor([2.0, 2.0, -2.0, -2.0]), clip_coef=0.2).sum().backward()
    assert ratio.grad.tolist() == pytest.approx([0.0, 2.0, 0.0, -2.0])


# ---------------------------------------------------------------- training loop (CPU smoke tests)

def tiny_cfg(total_steps):
    return PPOConfig(total_steps=total_steps, num_envs=2, num_steps=32, num_minibatches=2,
                     update_epochs=2, checkpoint_every=128)


SHORT_ENV = EnvConfig(max_episode_steps=40)


def read_log(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def test_smoke_train_writes_log_and_checkpoint(tmp_path):
    final = train_ppo(SHORT_ENV, PenaltyConfig(), tiny_cfg(256), seed=0, out_dir=tmp_path, device="cpu")
    assert final.exists() and load_checkpoint(final)["step"] == 256
    rows = read_log(tmp_path / "train_log.csv")
    assert len(rows) >= 4
    expected = {"step", "episode", "episode_raw_score", "episode_len", "lives_lost", "terminated",
                "approx_kl", "clip_frac", "entropy", "explained_var", "lr", "wall_time_s", "steps_per_s"}
    assert expected <= set(rows[0])
    assert all(int(r["episode_len"]) <= 40 for r in rows)


def test_resume_continues_step_count(tmp_path):
    train_ppo(SHORT_ENV, PenaltyConfig(), tiny_cfg(128), seed=0, out_dir=tmp_path, device="cpu")
    final = train_ppo(SHORT_ENV, PenaltyConfig(), tiny_cfg(256), seed=0, out_dir=tmp_path, device="cpu")
    assert load_checkpoint(final)["step"] == 256
    steps = [int(r["step"]) for r in read_log(tmp_path / "train_log.csv")]
    assert steps == sorted(steps) and steps[-1] > 128


def test_callback_receives_episode_rows(tmp_path):
    seen = []
    train_ppo(SHORT_ENV, PenaltyConfig(), tiny_cfg(128), seed=0, out_dir=tmp_path, device="cpu",
              on_episode=seen.append)
    assert len(seen) >= 2 and "episode_raw_score" in seen[0]
