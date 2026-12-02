"""Checks rebuilt stacks against a brute-force reference.  python test_replay_buffer.py"""
from collections import deque

import numpy as np

from replay_buffer import ReplayBuffer


def run(capacity, seed):
    rng = np.random.default_rng(seed)
    buf = ReplayBuffer(capacity, frame_shape=(1, 1), seed=seed)
    truth = {}          # slot -> (state, action, reward, next_state, done)
    uid, checked = 0, 0

    def frame():
        nonlocal uid
        uid += 1
        return np.full((1, 1), uid % 256, dtype=np.uint8)

    for _ in range(150):                       # games of random length
        f = frame()
        stack = deque([f] * 4, maxlen=4)
        length = int(rng.integers(1, 25))
        for t in range(length):
            state = np.stack(stack)
            a, r = int(rng.integers(4)), float(rng.integers(-1, 2))
            done = t == length - 1 or rng.random() < 0.1
            slot = buf.pos
            buf.add(f, a, r, done=done, first=t == 0)
            f = frame()
            stack.append(f)
            truth.pop(slot, None)
            truth[slot] = (state, a, r, np.stack(stack), done)
            if t == length - 1:
                truth.pop(buf.pos, None)
                buf.add(f, valid=False)
            elif buf.size > 8:
                idx = np.arange(buf.size)
                idx = idx[buf._usable(idx)]
                s, s2 = buf._stack(idx), buf._stack((idx + 1) % capacity)
                for k, i in enumerate(idx):
                    es, ea, er, es2, ed = truth[i]
                    assert np.array_equal(s[k], es), ("state", i)
                    assert np.array_equal(s2[k], es2), ("next state", i)
                    assert (buf.actions[i], buf.rewards[i], buf.dones[i]) == (ea, er, ed)
                    checked += 1
    batch = buf.sample(32)
    assert batch[0].shape == (32, 4, 1, 1) and batch[3].shape == (32, 4, 1, 1)
    return checked


if __name__ == "__main__":
    total = sum(run(c, s) for c in (16, 37, 100, 5000) for s in range(3))
    print(f"OK: {total:,} transitions verified")
