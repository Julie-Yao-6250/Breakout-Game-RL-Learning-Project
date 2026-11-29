"""A compact, fixed-size replay buffer for DQN transitions."""

import numpy as np
import torch


class ReplayBuffer:
    """Store transitions in preallocated NumPy arrays using circular FIFO."""

    def __init__(self, capacity: int, obs_shape: tuple[int, ...], device):
        self.capacity = capacity
        self.device = device
        shape = (capacity, *obs_shape)
        self.obs = np.empty(shape, dtype=np.uint8)
        self.next_obs = np.empty(shape, dtype=np.uint8)
        self.actions = np.empty(capacity, dtype=np.int64)
        self.rewards = np.empty(capacity, dtype=np.float32)
        self.terminated = np.empty(capacity, dtype=np.float32)
        self._position = 0
        self._size = 0

    def __len__(self) -> int:
        return self._size

    def add(self, obs, action, reward, next_obs, terminated) -> None:
        """Insert one transition, overwriting the oldest when full."""

        index = self._position
        self.obs[index] = obs
        self.next_obs[index] = next_obs
        self.actions[index] = action
        self.rewards[index] = reward
        self.terminated[index] = terminated

        self._position = (index + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(self, batch_size: int) -> dict[str, torch.Tensor]:
        """Sample uniformly while preserving each transition's alignment."""

        indices = np.random.randint(self._size, size=batch_size)
        return {
            "obs": torch.as_tensor(self.obs[indices], device=self.device),
            "actions": torch.as_tensor(self.actions[indices], device=self.device),
            "rewards": torch.as_tensor(self.rewards[indices], device=self.device),
            "next_obs": torch.as_tensor(self.next_obs[indices], device=self.device),
            "terminated": torch.as_tensor(
                self.terminated[indices], device=self.device
            ),
        }
