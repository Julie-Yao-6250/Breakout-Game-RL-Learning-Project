"""Stage 4 tests for the submission-bundle helpers (tools/make_submission.py)."""
import torch

from src.logger import save_checkpoint
from src.networks import ActorCritic, QNetwork
from tools.make_submission import export_model_fp16, folder_size_mb, load_model_fp16


def test_fp16_export_roundtrip_dqn(tmp_path):
    net = QNetwork(4)
    save_checkpoint(tmp_path / "latest.pt", model=net.state_dict(), target=net.state_dict(), step=1)
    out = export_model_fp16(tmp_path / "latest.pt", tmp_path / "small.pt")
    loaded = load_model_fp16(out, "dqn")
    x = torch.randint(0, 256, (2, 4, 84, 84), dtype=torch.uint8)
    assert torch.allclose(net(x), loaded(x), atol=1e-2)


def test_fp16_export_is_smaller_and_model_only(tmp_path):
    net = ActorCritic(4)
    save_checkpoint(tmp_path / "latest.pt", model=net.state_dict(), optimizer={"big": torch.zeros(10**6)}, step=1)
    out = export_model_fp16(tmp_path / "latest.pt", tmp_path / "small.pt")
    assert out.stat().st_size < (tmp_path / "latest.pt").stat().st_size / 2
    assert isinstance(load_model_fp16(out, "ppo"), ActorCritic)


def test_folder_size_mb(tmp_path):
    (tmp_path / "a.bin").write_bytes(b"x" * 1_000_000)
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.bin").write_bytes(b"x" * 500_000)
    assert abs(folder_size_mb(tmp_path) - 1.5) < 1e-9
