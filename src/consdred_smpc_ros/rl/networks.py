import torch
import torch.nn as nn


class MLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden=(256, 256), act=nn.ReLU):
        super().__init__()
        layers = []
        last = in_dim
        for h in hidden:
            layers += [nn.Linear(last, h), act()]
            last = h
        layers += [nn.Linear(last, out_dim)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class Actor(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, act_limit: float = 1.0, hidden=(256, 256)):
        super().__init__()
        self.body = MLP(obs_dim, act_dim, hidden=hidden)
        self.act_limit = float(act_limit)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.act_limit * torch.tanh(self.body(obs))


class QuantileCritic(nn.Module):
    """Outputs N quantiles for Z(s,a)."""
    def __init__(self, obs_dim: int, act_dim: int, n_quantiles: int = 32, hidden=(256, 256)):
        super().__init__()
        self.body = MLP(obs_dim + act_dim, n_quantiles, hidden=hidden)

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        x = torch.cat([obs, act], dim=-1)
        return self.body(x)
