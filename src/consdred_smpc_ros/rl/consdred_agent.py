"""ConsDRED (Algorithm 2) with a deterministic actor and distributional TD learning."""

import copy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from .networks import Actor, QuantileCritic
from .quantile_loss import quantile_huber_loss
from .replay_buffer import ReplayBuffer


@dataclass(frozen=True)
class Config:
    width: int = 32
    quantiles: int = 16
    batch: int = 128
    capacity: int = 1_000_000
    gamma: float = 0.998
    actor_lr: float = 0.001
    critic_lr: float = 0.001
    polyak: float = 0.005
    noise: float = 0.35
    residual_limit: float = 1.5
    gain_bound: Optional[float] = 0.6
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
        self.cfg = cfg
        self.actor = Actor(cfg.width, cfg.residual_limit, cfg.gain_bound)
        self.critic = QuantileCritic(cfg.width, cfg.quantiles)
        self.at = copy.deepcopy(self.actor).requires_grad_(False)
        self.ct = copy.deepcopy(self.critic).requires_grad_(False)
        self.opt_a = torch.optim.Adam(self.actor.parameters(), lr=cfg.actor_lr)
        self.opt_c = torch.optim.Adam(self.critic.parameters(), lr=cfg.critic_lr)
        self.taus = (torch.arange(cfg.quantiles) + 0.5) / cfg.quantiles
        self.buffer = ReplayBuffer(cfg.capacity, self.rng)
        self.updates = 0

    @torch.no_grad()
    def act(self, obs, explore=False):
        a = self.actor(torch.as_tensor(obs, dtype=torch.float32)).numpy()
        if explore:
            a = np.clip(
                a + self.rng.normal(0.0, self.cfg.noise, a.shape),
                -self.cfg.residual_limit,
                self.cfg.residual_limit,
            )
        return a

    def update(self):
        c = self.cfg
        if self.buffer.size < c.batch:
            return None
        obs, action, signals, nxt, done = torch.from_numpy(self.buffer.sample(c.batch)).split(
            [16, 3, 3, 16, 1], dim=1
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
                updates=self.updates,
                format=1,
            ),
            path,
        )


def load_actor(path):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data["format"] != 1:
        raise ValueError("Expected a ConsDRED v1 actor with a 16-dimensional observation")
    cfg = Config(**data["config"])
    actor = Actor(cfg.width, cfg.residual_limit, cfg.gain_bound)
    actor.load_state_dict(data["actor"])
    return actor.eval().requires_grad_(False)
