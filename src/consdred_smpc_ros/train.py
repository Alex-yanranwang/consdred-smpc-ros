"""Sequential ConsDRED training. Table III never participates in model selection."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from .rl.consdred_agent import Agent, Config
from .simulation import Simulator


def sample_winds(rng, batch):
    return np.column_stack((rng.uniform(-3.0, 3.0, (batch, 2)), np.zeros(batch)))


def train(out, episodes=1000, seed=7, tolerance=5.0, limit=50.0, optimizer="sgd"):
    if episodes < 1:
        raise ValueError("positive episode count required")
    torch.set_num_threads(1)
    rng = np.random.default_rng(seed)
    sim = Simulator()
    agent = Agent(Config(tolerance=tolerance, cost_limit=limit, optimizer=optimizer), seed)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "training.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "episodes",
                "updates",
                "train_reward",
                "train_cost",
                "train_rmse",
                "cost_updates",
                "critic_loss",
                "predicted_reward",
                "predicted_envelope",
                "predicted_zone",
                "wind_x",
                "wind_y",
                "envelope",
                "zone",
                "active_qps",
            ]
        )
        for episode in range(1, episodes + 1):
            wind = sample_winds(rng, 1)
            metrics, logs, _ = sim.run(
                wind, seed + episode, policy=lambda o: agent.act(o, True), train=agent
            )
            summary = np.mean([row[1:] for row in logs], axis=0)
            if not np.isfinite(summary).all():
                raise FloatingPointError("nonfinite distributional update")
            writer.writerow(
                [
                    episode,
                    agent.updates,
                    metrics["reward"][0],
                    metrics["constraint"][0],
                    metrics["rmse"][0],
                    sum(row[0] == "constraint" for row in logs),
                    *summary,
                    *wind[0, :2],
                    metrics["envelope"][0],
                    metrics["zone"][0],
                    metrics["active_qps"][0],
                ]
            )
            f.flush()
            if episode % 50 == 0 or episode == episodes:
                agent.export(out / "actor.pt", episode)
                print(
                    f"Episode {episode:4d}, updates {agent.updates}, "
                    f"RMSE {metrics['rmse'][0]:.4f} m",
                    flush=True,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/train"))
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--tolerance", type=float, default=5.0, help="constraint tolerance tau_c"
    )
    parser.add_argument("--limit", type=float, default=50.0, help="constraint limit b_i")
    parser.add_argument("--optimizer", choices=("sgd", "adam"), default="sgd")
    train(**vars(parser.parse_args()))
