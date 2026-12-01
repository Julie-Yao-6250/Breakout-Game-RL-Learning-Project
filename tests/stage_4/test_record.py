"""Stage 4 tests for the gameplay recorder (tools/record_gameplay.py)."""
import imageio.v2 as imageio

from src.config import EnvConfig
from src.logger import save_checkpoint
from src.networks import ActorCritic, QNetwork
from tools.record_gameplay import record_episode

SHORT_ENV = EnvConfig(max_episode_steps=30)


def test_records_dqn_gif(tmp_path):
    ckpt = tmp_path / "dqn.pt"
    save_checkpoint(ckpt, model=QNetwork(4).state_dict(), step=0)
    out = tmp_path / "play.gif"
    info = record_episode(ckpt, "dqn", out, env_cfg=SHORT_ENV, seed=1, epsilon=0.0, device="cpu")
    # GIF encoders merge identical consecutive frames, so only the size is checked here (frame count: mp4 test).
    assert out.exists() and imageio.mimread(out)[0].shape[:2] == (210, 160)
    assert set(info) >= {"raw_score", "steps", "lives_left", "terminated", "truncated"}


def test_records_ppo_mp4(tmp_path):
    ckpt = tmp_path / "ppo.pt"
    save_checkpoint(ckpt, model=ActorCritic(4).state_dict(), step=0)
    out = tmp_path / "play.mp4"
    info = record_episode(ckpt, "ppo", out, env_cfg=SHORT_ENV, seed=1, device="cpu")
    assert out.exists() and info["steps"] <= 30
    frames = imageio.mimread(out)
    assert len(frames) == info["steps"] + 1 and frames[0].shape[:2] == (210, 160)   # reset frame + one per step


def test_max_steps_caps_the_recording(tmp_path):
    ckpt = tmp_path / "dqn.pt"
    save_checkpoint(ckpt, model=QNetwork(4).state_dict(), step=0)
    info = record_episode(ckpt, "dqn", tmp_path / "p.gif", env_cfg=EnvConfig(), seed=1, max_steps=12, device="cpu")
    assert info["steps"] == 12
