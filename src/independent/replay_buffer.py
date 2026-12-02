"""Memory-efficient replay buffer: stores each 84x84 frame once and rebuilds stacks."""
import numpy as np


class ReplayBuffer:
    def __init__(self, capacity, frame_shape=(84, 84), stack=4, seed=0):
        self.capacity, self.stack = capacity, stack
        self.frames = np.zeros((capacity, *frame_shape), dtype=np.uint8)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)   # do not bootstrap
        self.first = np.zeros(capacity, dtype=bool)         # first frame of a game
        self.valid = np.zeros(capacity, dtype=bool)         # can be sampled
        self.pos = 0
        self.size = 0
        self.rng = np.random.default_rng(seed)

    def add(self, frame, action=0, reward=0.0, done=False, first=False, valid=True):
        """`frame` is the newest frame of the state in which `action` was taken.

        When a game ends, add its final frame once with valid=False so that it
        can serve as the next state of the last transition.
        """
        i = self.pos
        self.frames[i] = frame
        self.actions[i] = action
        self.rewards[i] = reward
        self.dones[i] = done
        self.first[i] = first
        self.valid[i] = valid
        self.pos = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def _stack(self, idx):
        columns = [idx]
        for _ in range(self.stack - 1):
            cur = columns[-1]
            # At the start of a game, repeat the first frame (same as
            # FrameStackObservation's default "reset" padding).
            columns.append(np.where(self.first[cur], cur, (cur - 1) % self.capacity))
        return self.frames[np.stack(columns[::-1], axis=1)]

    def _usable(self, idx):
        newest = (self.pos - 1) % self.capacity
        ok = self.valid[idx] & (idx != newest)              # next frame must exist
        if self.size == self.capacity:                      # history not overwritten
            ok &= (idx - self.pos) % self.capacity >= self.stack - 1
        return ok

    def sample(self, batch_size):
        chosen = np.empty(0, dtype=np.int64)
        while len(chosen) < batch_size:
            idx = self.rng.integers(0, self.size, size=batch_size)
            chosen = np.concatenate([chosen, idx[self._usable(idx)]])
        idx = chosen[:batch_size]
        return (self._stack(idx), self.actions[idx], self.rewards[idx],
                self._stack((idx + 1) % self.capacity), self.dones[idx])
