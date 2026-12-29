import numpy as np

from ..scenario import HORIZON

WIDTHS = (16, 3 * HORIZON, 3, 16, 1)


class ReplayBuffer:
    """Rows are [s(16), w(3N), r(1), costs(2), s'(16), terminal(1)]."""

    def __init__(self, capacity, rng):
        self.data = np.empty((capacity, sum(WIDTHS)), dtype=np.float32)
        self.cursor = self.size = 0
        self.rng = rng

    def push(self, obs, action, reward, costs, successor, done):
        rows = np.column_stack((obs, action, reward, costs, successor, done))
        n = len(rows)
        if n > len(self.data):
            raise ValueError("Replay capacity smaller than batch of transitions")
        self.data[(self.cursor + np.arange(n)) % len(self.data)] = rows
        self.cursor = (self.cursor + n) % len(self.data)
        self.size = min(self.size + n, len(self.data))

    def sample(self, n):
        return self.data[self.rng.integers(self.size, size=n)]
