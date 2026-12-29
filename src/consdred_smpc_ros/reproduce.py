"""Train independent policies and select on random training-range winds before evaluation."""

import argparse
import shutil
from pathlib import Path

import numpy as np
import torch

from .evaluate import evaluate, write_csv
from .report import report
from .rl.consdred_agent import load_actor
from .sensitivity import sensitivity
from .simulation import Simulator
from .train import sample_winds, train

SEEDS = (7, 11, 23)
VALIDATION_WIND = 1000007
VALIDATION_NOISE = 2000007


def select(out, seeds=SEEDS):
    """Compare final actors on the same 48 flights without using any Table III statistics."""
    torch.set_num_threads(1)
    winds = sample_winds(np.random.default_rng(VALIDATION_WIND), 48)
    sim = Simulator()
    records = []
    for seed in seeds:
        checkpoint = out / "variants" / f"seed{seed}" / "actor.pt"
        model = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if model["seed"] != seed or model["episode"] != 1000 or model["updates"] != 199873:
            raise ValueError(f"Incomplete or mismatched training run for seed {seed}")
        actor = load_actor(checkpoint)
        metrics, _, _ = sim.run(
            winds, VALIDATION_NOISE, policy=lambda obs: actor(torch.from_numpy(obs)).numpy()
        )
        cfg = model["config"]
        cost = max(metrics[k].mean() for k in ("discounted_envelope", "discounted_zone"))
        excess = max(0.0, cost - cfg["cost_limit"] - cfg["tolerance"])
        records.append(
            dict(
                seed=seed,
                trials=len(winds),
                successes=int(metrics["success"].sum()),
                excess=excess,
                rmse_all=metrics["rmse"].mean(),
                selected=False,
            )
        )
    best = min(records, key=lambda r: (r["excess"], -r["successes"], r["rmse_all"], r["seed"]))
    best["selected"] = True
    write_csv(out / "validation.csv", records)
    for name in ("actor.pt", "training.csv"):
        shutil.copyfile(out / "variants" / f"seed{best['seed']}" / name, out / name)
    print(f"Selected final actor from seed {best['seed']} on 48 validation flights", flush=True)
    return best["seed"]


def reproduce(out):
    for seed in SEEDS:
        train(out / "variants" / f"seed{seed}", seed=seed)
    evaluate_final_actors(out)


def evaluate_final_actors(out):
    winner = select(out)
    for seed in SEEDS:
        variant = out / "variants" / f"seed{seed}"
        evaluate(variant / "actor.pt", variant)
        if seed == winner:
            for name in (
                "run.json",
                "trials.csv",
                "summary.csv",
                "samples.npz",
                "profiles.npz",
            ):
                shutil.copyfile(variant / name, out / name)
            for trace in variant.glob("F[123]_*.csv"):
                shutil.copyfile(trace, out / trace.name)
    report(out)
    sensitivity(out / "actor.pt", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, nargs="?", default=Path("runs/reproduction"))
    reproduce(**vars(parser.parse_args()))
