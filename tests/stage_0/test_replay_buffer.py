"""Tests for src/replay_buffer.py and src/logger.py."""
import csv

import numpy as np
import torch

from src.logger import CSVLogger, load_checkpoint, save_checkpoint
from src.networks import QNetwork
from src.replay_buffer import ReplayBuffer


def obs(v):
    return np.full((4, 84, 84), v, dtype=np.uint8)


def test_buffer_dtype_uint8():
    buf = ReplayBuffer(capacity=10, obs_shape=(4, 84, 84), device="cpu")
    assert buf.obs.dtype == np.uint8
    assert buf.next_obs.dtype == np.uint8


def test_buffer_len_and_fifo_wrap():
    buf = ReplayBuffer(capacity=5, obs_shape=(4, 84, 84), device="cpu")
    for i in range(7):
        buf.add(obs(i), i % 4, float(i), obs(i + 1), False)
    assert len(buf) == 5
    stored = sorted(int(buf.obs[j, 0, 0, 0]) for j in range(5))
    assert stored == [2, 3, 4, 5, 6]  # 0 and 1 overwritten (FIFO)


def test_buffer_sample_shapes_and_types():
    buf = ReplayBuffer(capacity=20, obs_shape=(4, 84, 84), device="cpu")
    for i in range(20):
        buf.add(obs(i), 1, 1.0, obs(i + 1), i == 19)
    b = buf.sample(8)
    assert b["obs"].shape == (8, 4, 84, 84) and b["obs"].dtype == torch.uint8
    assert b["next_obs"].shape == (8, 4, 84, 84)
    assert b["actions"].shape == (8,) and b["actions"].dtype == torch.long
    assert b["rewards"].shape == (8,) and b["rewards"].dtype == torch.float32
    assert b["terminated"].shape == (8,) and b["terminated"].dtype == torch.float32


def test_sample_keeps_transition_aligned():
    buf = ReplayBuffer(capacity=10, obs_shape=(4, 84, 84), device="cpu")
    for i in range(10):
        buf.add(obs(i), i % 4, float(i), obs(i + 1), False)
    b = buf.sample(10)
    first = b["obs"][:, 0, 0, 0].long()
    assert torch.equal(b["next_obs"][:, 0, 0, 0].long(), first + 1)
    assert torch.equal(b["rewards"], first.float())


def test_csv_logger_appends_rows(tmp_path):
    path = tmp_path / "log.csv"
    log = CSVLogger(path)
    log.log({"step": 1, "score": 2.0})
    log.log({"step": 2, "score": 3.0})
    rows = list(csv.DictReader(open(path)))
    assert [r["step"] for r in rows] == ["1", "2"]


def test_csv_logger_resumes_without_duplicate_header(tmp_path):
    path = tmp_path / "log.csv"
    CSVLogger(path).log({"step": 1})
    CSVLogger(path).log({"step": 2})
    assert open(path).read().count("step") == 1


def test_checkpoint_roundtrip(tmp_path):
    net = QNetwork(4)
    opt = torch.optim.Adam(net.parameters(), lr=1e-4)
    path = tmp_path / "ckpt.pt"
    save_checkpoint(path, model=net.state_dict(), optimizer=opt.state_dict(), step=1234, epsilon=0.5)
    net2 = QNetwork(4)
    state = load_checkpoint(path)
    net2.load_state_dict(state["model"])
    assert state["step"] == 1234 and state["epsilon"] == 0.5
    for a, b in zip(net.parameters(), net2.parameters()):
        assert torch.equal(a, b)
