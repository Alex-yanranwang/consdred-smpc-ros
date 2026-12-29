import torch
from torch import nn

from ..scenario import HORIZON


def mlp(din, dout, width):
    return nn.Sequential(
        nn.Linear(din, width),
        nn.ReLU(),
        nn.Linear(width, width),
        nn.ReLU(),
        nn.Linear(width, dout),
    )


class Actor(nn.Module):
    """Stage-major residual acceleration vector for Algorithm 1, line 6."""

    def __init__(self, width, limit, gain_bound=None, horizon=HORIZON):
        super().__init__()
        self.body = mlp(16, 3 * horizon, width)
        self.limit = limit
        self.gain_bound = gain_bound
        nn.init.uniform_(self.body[-1].weight, -0.003, 0.003)
        nn.init.zeros_(self.body[-1].bias)

    def forward(self, obs, noise=0.0):
        x = obs
        for layer in self.body:
            # Algorithm 2, line 4 perturbs actor parameters, not the command.
            if noise and isinstance(layer, nn.Linear):
                x = nn.functional.linear(
                    x,
                    layer.weight + noise * torch.randn_like(layer.weight),
                    layer.bias + noise * torch.randn_like(layer.bias),
                )
            else:
                x = layer(x)
        direction = torch.tanh(x)
        if self.gain_bound is None:
            return self.limit * direction
        # Only for reading earlier three-output checkpoints.
        return self.limit * torch.tanh(self.gain_bound * obs[:, 13:16] * direction / self.limit)


class QuantileCritic(nn.Module):
    """Separate distributions for reward, flight envelope and unsafe zone."""

    def __init__(self, width, quantiles):
        super().__init__()
        self.heads = nn.ModuleList(mlp(16 + 3 * HORIZON, quantiles, width) for _ in range(3))

    def forward(self, obs, act):
        x = torch.cat((obs, act), dim=-1)
        return torch.stack([head(x) for head in self.heads], dim=1)
