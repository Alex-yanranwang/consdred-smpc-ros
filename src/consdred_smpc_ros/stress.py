"""Exercise active SADF feedback constraints separately from Table III."""

import argparse
from pathlib import Path

import torch

from .evaluate import write_csv
from .mpc.flight import axis
from .rl.consdred_agent import load_actor
from .scenario import WINDS
from .simulation import Simulator


def stress(checkpoint, out):
    actor = load_actor(checkpoint)
    sim = Simulator()
    rows = []
    for bound in (5.0, 4.0, 3.0):
        sim.ctrl.xy = axis(4, max_acc=bound)
        try:
            metrics, _, _ = sim.run(
                WINDS, 500001, policy=lambda o: actor(torch.from_numpy(o)).numpy()
            )
        except RuntimeError as exc:
            if "infeasible" not in str(exc):
                raise
            rows.append(
                dict(bound=bound, case="batch", status=str(exc), rmse=None, active_ticks=None)
            )
            continue
        for i in range(3):
            rows.append(
                dict(
                    bound=bound,
                    case=i + 1,
                    status="completed",
                    rmse=metrics["rmse"][i],
                    active_ticks=metrics["active_qps"][i],
                )
            )
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "active.csv", rows)
    for row in rows:
        print(row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("models/actor.pt"))
    parser.add_argument("--out", type=Path, default=Path("runs/stress"))
    stress(**vars(parser.parse_args()))
