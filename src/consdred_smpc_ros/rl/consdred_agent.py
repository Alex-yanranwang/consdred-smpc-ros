"""ConsDRED (Algorithm 2) with a deterministic actor and distributional TD learning."""

import copy
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from ..scenario import HORIZON
from .networks import Actor, QuantileCritic
from .quantile_loss import quantile_huber_loss
from .replay_buffer import WIDTHS, ReplayBuffer


@dataclass(frozen=True)
class Config:
    optimizer: str = "sgd"
    width: int = 32
    quantiles: int = 16
    batch: int = 128
    capacity: int = 1_000_000
    gamma: float = 0.998
    actor_lr: float = 0.001
    critic_lr: float = 0.001
    polyak: float = 0.005
    noise: float = 0.05
    residual_limit: float = 1.5
    horizon: int = HORIZON
    cost_limit: float = 50.0
    tolerance: float = 5.0


def policy_loss(values, limit, tolerance):
    excess = values[1:] - (limit + tolerance)
    violated = excess.detach() > 0
    if violated.any():
        return values[1:][violated].mean(), "constraint"
    return -values[0], "reward"


def bellman(signals, done, z, gamma):
    return signals.unsqueeze(-1) + gamma * (1.0 - done.unsqueeze(-1)) * z


class Agent:
    def __init__(self, cfg, seed):
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.seed = seed
        self.cfg = cfg
        self.actor = Actor(cfg.width, cfg.residual_limit)
        self.critic = QuantileCritic(cfg.width, cfg.quantiles)
        self.at = copy.deepcopy(self.actor).requires_grad_(False)
        self.ct = copy.deepcopy(self.critic).requires_grad_(False)
        optimizer = {"sgd": torch.optim.SGD, "adam": torch.optim.Adam}[cfg.optimizer]
        self.opt_a = optimizer(self.actor.parameters(), lr=cfg.actor_lr)
        self.opt_c = optimizer(self.critic.parameters(), lr=cfg.critic_lr)
        self.taus = (torch.arange(cfg.quantiles) + 0.5) / cfg.quantiles
        self.buffer = ReplayBuffer(cfg.capacity, self.rng)
        self.updates = 0

    @torch.no_grad()
    def act(self, obs, explore=False):
        return self.actor(
            torch.as_tensor(obs, dtype=torch.float32), self.cfg.noise if explore else 0.0
        ).numpy()

    def update(self):
        c = self.cfg
        if self.buffer.size < c.batch:
            return None
        obs, action, signals, nxt, done = torch.from_numpy(self.buffer.sample(c.batch)).split(
            WIDTHS, dim=1
        )
        with torch.no_grad():
            target = bellman(signals, done, self.ct(nxt, self.at(nxt)), c.gamma)
        z = self.critic(obs, action)
        loss_q = quantile_huber_loss(z.flatten(0, 1), target.flatten(0, 1), self.taus)
        self.opt_c.zero_grad()
        loss_q.backward()
        self.opt_c.step()
        self.critic.requires_grad_(False)
        values = self.critic(obs, self.actor(obs)).mean((0, 2))
        loss_a, mode = policy_loss(values, c.cost_limit, c.tolerance)
        self.opt_a.zero_grad()
        loss_a.backward()
        self.opt_a.step()
        self.critic.requires_grad_(True)
        with torch.no_grad():
            for source, dest in ((self.actor, self.at), (self.critic, self.ct)):
                for p, t in zip(source.parameters(), dest.parameters()):
                    t.lerp_(p, c.polyak)
        self.updates += 1
        return mode, float(loss_q.detach()), *values.detach().tolist()

    def export(self, path, episode):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            dict(
                actor=self.actor.state_dict(),
                config=asdict(self.cfg),
                episode=episode,
                seed=self.seed,
                updates=self.updates,
                format=2,
            ),
            path,
        )


def load_actor(path):
    data = torch.load(path, map_location="cpu", weights_only=True)
    cfg = data["config"]
    if data["format"] == 1:
        actor = Actor(cfg["width"], cfg["residual_limit"], cfg["gain_bound"], horizon=1)
    elif data["format"] == 2 and cfg["horizon"] == HORIZON:
        actor = Actor(cfg["width"], cfg["residual_limit"])
    else:
        raise ValueError("Incompatible ConsDRED actor or prediction horizon")
    actor.load_state_dict(data["actor"])
    return actor.eval().requires_grad_(False)
