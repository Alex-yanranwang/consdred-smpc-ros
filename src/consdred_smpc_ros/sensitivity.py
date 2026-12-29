"""Check sensitivity to the unreported arrival tolerance on paired trials."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .evaluate import COUNTS, summarize, write_csv
from .rl.consdred_agent import load_actor
from .scenario import WINDS
from .simulation import GOAL_RADIUS, Simulator


def sensitivity(checkpoint, out, seed=3100000):
    torch.set_num_threads(1)
    actor = load_actor(checkpoint)
    rows = []
    for radius in (0.10, GOAL_RADIUS, 0.30):
        sim = Simulator(goal_radius=radius)
        for case, (wind, n) in enumerate(zip(WINDS, COUNTS), 1):
            metrics, _, _ = sim.run(
                np.tile(wind, (n, 1)),
                seed + case,
                policy=lambda obs: actor(torch.from_numpy(obs)).numpy(),
            )
            rows.append(dict(case=case, radius_m=radius, **summarize(metrics)))
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "sensitivity.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("models/actor.pt"))
    parser.add_argument("--out", type=Path, default=Path("runs/sensitivity"))
    parser.add_argument("--seed", type=int, default=3100000)
    sensitivity(**vars(parser.parse_args()))
