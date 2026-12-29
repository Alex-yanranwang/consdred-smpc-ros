import torch
from torch import nn


def mlp(din, dout, width):
    return nn.Sequential(
        nn.Linear(din, width),
        nn.ReLU(),
        nn.Linear(width, width),
        nn.ReLU(),
        nn.Linear(width, dout),
    )


class Actor(nn.Module):
    """Residual acceleration w, in m/s^2. Broadcast over the horizon."""

    def __init__(self, width, limit, gain_bound):
        super().__init__()
        self.body = mlp(16, 3, width)
        self.limit = limit
        self.gain_bound = gain_bound
        nn.init.zeros_(self.body[-1].weight)
        nn.init.zeros_(self.body[-1].bias)

    def forward(self, obs):
        direction = torch.tanh(self.body(obs))
        if self.gain_bound is None:
            return self.limit * direction
        return self.limit * torch.tanh(self.gain_bound * obs[:, 13:16] * direction / self.limit)


class QuantileCritic(nn.Module):
    """Separate distributions for reward, flight envelope and unsafe zone."""

    def __init__(self, width, quantiles):
        super().__init__()
        self.heads = nn.ModuleList(mlp(19, quantiles, width) for _ in range(3))

    def forward(self, obs, act):
        x = torch.cat((obs, act), dim=-1)
        return torch.stack([head(x) for head in self.heads], dim=1)
