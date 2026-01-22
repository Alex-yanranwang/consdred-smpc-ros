from dataclasses import dataclass
import os
import numpy as np
import torch
import torch.optim as optim

from .networks import Actor, QuantileCritic
from .quantile_loss import quantile_huber_loss
from .replay_buffer import ReplayBuffer


@dataclass
class ConsDREDConfig:
    obs_dim: int
    act_dim: int
    act_limit: float = 1.0
    n_quantiles: int = 32
    gamma: float = 0.99
    tau_polyak: float = 0.005
    actor_lr: float = 1e-4
    critic_lr: float = 1e-3
    batch_size: int = 256
    replay_size: int = 200000
    exploration_noise: float = 0.1
    cost_limit: float = 0.05
    tolerance_eta: float = 0.0
    device: str = "cpu"


class ConsDREDAgent:
    """ConsDRED-style constrained distributional RL estimator.

    - Actor outputs disturbance vector a ≈ \hat w (mean-like).
    - Critics output return distributions via quantiles.
    - Update rule:
        if E[cost] > cost_limit + eta -> minimize cost
        else -> maximize reward
    """

    def __init__(self, cfg: ConsDREDConfig):
        self.cfg = cfg
        self.device = torch.device(cfg.device)

        self.actor = Actor(cfg.obs_dim, cfg.act_dim, cfg.act_limit).to(self.device)
        self.actor_targ = Actor(cfg.obs_dim, cfg.act_dim, cfg.act_limit).to(self.device)
        self.actor_targ.load_state_dict(self.actor.state_dict())

        self.critic_r = QuantileCritic(cfg.obs_dim, cfg.act_dim, cfg.n_quantiles).to(self.device)
        self.critic_r_targ = QuantileCritic(cfg.obs_dim, cfg.act_dim, cfg.n_quantiles).to(self.device)
        self.critic_r_targ.load_state_dict(self.critic_r.state_dict())

        self.critic_c = QuantileCritic(cfg.obs_dim, cfg.act_dim, cfg.n_quantiles).to(self.device)
        self.critic_c_targ = QuantileCritic(cfg.obs_dim, cfg.act_dim, cfg.n_quantiles).to(self.device)
        self.critic_c_targ.load_state_dict(self.critic_c.state_dict())

        self.pi_opt = optim.Adam(self.actor.parameters(), lr=cfg.actor_lr)
        self.qr_opt = optim.Adam(self.critic_r.parameters(), lr=cfg.critic_lr)
        self.qc_opt = optim.Adam(self.critic_c.parameters(), lr=cfg.critic_lr)

        self.replay = ReplayBuffer(cfg.obs_dim, cfg.act_dim, cfg.replay_size)

        taus = (torch.arange(cfg.n_quantiles, device=self.device).float() + 0.5) / cfg.n_quantiles
        self.taus = taus
        self.total_updates = 0

    @torch.no_grad()
    def act(self, obs: np.ndarray, explore: bool = True) -> np.ndarray:
        o = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        a = self.actor(o).cpu().numpy()[0]
        if explore:
            a = a + np.random.randn(*a.shape) * self.cfg.exploration_noise
        return np.clip(a, -self.cfg.act_limit, self.cfg.act_limit)

    def store(self, obs, act, rew, cost, next_obs, done):
        self.replay.store(obs, act, rew, cost, next_obs, done)

    def _polyak_update(self, net, net_targ):
        with torch.no_grad():
            for p, p_t in zip(net.parameters(), net_targ.parameters()):
                p_t.data.mul_(1 - self.cfg.tau_polyak).add_(self.cfg.tau_polyak * p.data)

    def update(self, updates: int = 1):
        if self.replay.size < self.cfg.batch_size:
            return {}

        logs = {}
        for _ in range(updates):
            batch = self.replay.sample_batch(self.cfg.batch_size)
            obs = torch.tensor(batch.obs, dtype=torch.float32, device=self.device)
            act = torch.tensor(batch.act, dtype=torch.float32, device=self.device)
            rew = torch.tensor(batch.rew, dtype=torch.float32, device=self.device).unsqueeze(-1)
            cost = torch.tensor(batch.cost, dtype=torch.float32, device=self.device).unsqueeze(-1)
            next_obs = torch.tensor(batch.next_obs, dtype=torch.float32, device=self.device)
            done = torch.tensor(batch.done, dtype=torch.float32, device=self.device).unsqueeze(-1)

            with torch.no_grad():
                next_act = self.actor_targ(next_obs)
                z_r_next = self.critic_r_targ(next_obs, next_act)
                z_c_next = self.critic_c_targ(next_obs, next_act)
                targ_r = rew + self.cfg.gamma * (1 - done) * z_r_next
                targ_c = cost + self.cfg.gamma * (1 - done) * z_c_next

            pred_r = self.critic_r(obs, act)
            pred_c = self.critic_c(obs, act)

            loss_qr = quantile_huber_loss(pred_r, targ_r, self.taus)
            loss_qc = quantile_huber_loss(pred_c, targ_c, self.taus)

            self.qr_opt.zero_grad()
            loss_qr.backward()
            self.qr_opt.step()

            self.qc_opt.zero_grad()
            loss_qc.backward()
            self.qc_opt.step()

            # Policy improvement
            pi_act = self.actor(obs)
            r_est = self.critic_r(obs, pi_act).mean(dim=1).mean()
            c_est = self.critic_c(obs, pi_act).mean(dim=1).mean()

            if c_est > (self.cfg.cost_limit + self.cfg.tolerance_eta):
                loss_pi = c_est
                mode = "min_cost"
            else:
                loss_pi = -r_est
                mode = "max_reward"

            self.pi_opt.zero_grad()
            loss_pi.backward()
            self.pi_opt.step()

            self._polyak_update(self.actor, self.actor_targ)
            self._polyak_update(self.critic_r, self.critic_r_targ)
            self._polyak_update(self.critic_c, self.critic_c_targ)

            self.total_updates += 1
            logs = {
                "loss_qr": float(loss_qr.item()),
                "loss_qc": float(loss_qc.item()),
                "loss_pi": float(loss_pi.item()),
                "r_est": float(r_est.item()),
                "c_est": float(c_est.item()),
                "mode": mode,
                "updates": int(self.total_updates),
            }
        return logs

    def save(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            "actor": self.actor.state_dict(),
            "critic_r": self.critic_r.state_dict(),
            "critic_c": self.critic_c.state_dict(),
            "cfg": self.cfg.__dict__,
            "total_updates": self.total_updates,
        }, path)

    def load(self, path: str, map_location="cpu"):
        ckpt = torch.load(path, map_location=map_location)
        self.actor.load_state_dict(ckpt["actor"])
        self.critic_r.load_state_dict(ckpt["critic_r"])
        self.critic_c.load_state_dict(ckpt["critic_c"])
        self.actor_targ.load_state_dict(self.actor.state_dict())
        self.critic_r_targ.load_state_dict(self.critic_r.state_dict())
        self.critic_c_targ.load_state_dict(self.critic_c.state_dict())
        self.total_updates = int(ckpt.get("total_updates", 0))
