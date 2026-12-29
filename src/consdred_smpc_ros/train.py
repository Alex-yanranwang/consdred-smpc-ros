"""Reproducible batched simulation training and held-out model selection."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from .rl.consdred_agent import Agent, Config
from .simulation import Simulator


def sample_winds(rng, batch):
    return np.column_stack((rng.uniform(-3.0, 3.0, (batch, 2)), np.zeros(batch)))


def train(out, episodes=1000, batch=20, seed=7, tolerance=5.0, limit=50.0, direct=False):
    if batch < 1 or episodes < 1:
        raise ValueError("positive episodes and parallel count required")
    torch.set_num_threads(1)
    rng = np.random.default_rng(seed)
    validation = sample_winds(np.random.default_rng(seed + 1000000), 48)
    sim = Simulator()
    agent = Agent(
        Config(tolerance=tolerance, cost_limit=limit, gain_bound=None if direct else 0.6),
        seed,
    )
    out.mkdir(parents=True, exist_ok=True)
    best = None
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
                "val_reward",
                "val_cost",
                "val_rmse",
                "selected",
            ]
        )
        for start in range(0, episodes, batch):
            b = min(batch, episodes - start)
            metrics, logs, _ = sim.run(
                sample_winds(rng, b),
                seed + start + 1,
                policy=lambda o: agent.act(o, True),
                train=agent,
            )
            val, _, _ = sim.run(validation, seed + 2000000, policy=agent.act)
            score = (
                -max(0.0, max(val["envelope"].mean(), val["zone"].mean()) - limit - tolerance),
                val["reward"].mean(),
            )
            improved = best is None or score > best
            if improved:
                best = score
                agent.export(out / "actor.pt", start + b)
            summary = np.mean([row[1:] for row in logs], axis=0)
            writer.writerow(
                [
                    start + b,
                    agent.updates,
                    metrics["reward"].mean(),
                    metrics["constraint"].mean(),
                    metrics["rmse"].mean(),
                    sum(row[0] == "constraint" for row in logs),
                    *summary,
                    val["reward"].mean(),
                    val["constraint"].mean(),
                    val["rmse"].mean(),
                    int(improved),
                ]
            )
            f.flush()
            print(
                f"Episode {start + b:4d}, validation return {score[1]:.5f}, mean violations {val['constraint'].mean():.2f}, "
                f"RMSE {val['rmse'].mean():.4f} {'*' if improved else ''}",
                flush=True,
            )
    agent.export(out / "last.pt", episodes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/train"))
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--batch", type=int, default=20, help="simultaneous episodes")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--tolerance", type=float, default=5.0, help="constraint tolerance tau_c in Algorithm 2"
    )
    parser.add_argument(
        "--limit", type=float, default=50.0, help="constraint limit b_i in Algorithm 2"
    )
    parser.add_argument(
        "--direct", action="store_true", help="plain tanh actor without wind-gain prior"
    )
    train(**vars(parser.parse_args()))
