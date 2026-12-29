"""Paired evaluation, with Table III data kept outside the simulation."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .rl.consdred_agent import load_actor
from .scenario import WINDS
from .simulation import FIELDS, Simulator
from .terminology import CONTROLLERS

COUNTS = (60, 80, 80)
MODES = tuple(CONTROLLERS)


def summarize(metrics):
    ok = metrics["success"]
    summary = dict(trials=len(ok), successes=int(ok.sum()))
    for key in (
        "rmse",
        "constraint",
        "sum_error",
        "peak_error",
        "final_error",
        "reward",
        "active_qps",
    ):
        vals = metrics[key]
        summary[key + "_all"] = float(vals.mean())
        summary[key + "_success"] = float(vals[ok].mean()) if ok.any() else None
        summary[key + "_var_success"] = float(vals[ok].var()) if ok.any() else None
    return summary


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def evaluate(checkpoint, out, seed=3100000, trials=None):
    torch.set_num_threads(1)
    actor = load_actor(checkpoint)

    def policy(obs):
        return actor(torch.from_numpy(obs)).numpy()

    if trials is not None and trials < 1:
        raise ValueError("trials must be positive")
    out.mkdir(parents=True, exist_ok=True)
    results, summary = [], []
    sim = Simulator()
    for i, (wind, count) in enumerate(zip(WINDS, COUNTS), 1):
        n = trials or count
        inputs = np.tile(wind, (n, 1))
        for mode in MODES:
            metrics, _, trace = sim.run(inputs, seed + i, mode=mode, policy=policy, trace=True)
            np.savetxt(
                out / f"F{i}_{mode}.csv",
                trace,
                delimiter=",",
                header=",".join(FIELDS),
                fmt="%.8g",
                comments="",
            )
            for j in range(n):
                results.append(
                    dict(
                        case=i,
                        method=mode,
                        trial=j + 1,
                        **{k: v[j].item() for k, v in metrics.items()},
                    )
                )
            row = dict(case=i, method=mode, **summarize(metrics))
            summary.append(row)
            rmse = row["rmse_success"]
            pretty = f"{rmse:.4f}" if rmse is not None else "n/a"
            print(
                f"E_f,{i}  {CONTROLLERS[mode]:20}  {row['successes']:2d}/{n:2d} successful flights  "
                f"RMSE (successful) {pretty} m  "
                f"RMSE (all) {row['rmse_all']:.4f} m  mean violations (all) {row['constraint_all']:.2f}"
            )
    write_csv(out / "trials.csv", results)
    write_csv(out / "summary.csv", summary)
    model = torch.load(checkpoint, weights_only=True, map_location="cpu")
    run = dict(
        base_seed=seed,
        scenario_seeds=[seed + i for i in (1, 2, 3)],
        counts=[trials] * 3 if trials else COUNTS,
        sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        episode=model["episode"],
        updates=model["updates"],
        config=model["config"],
    )
    (out / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("models/actor.pt"))
    parser.add_argument("--out", type=Path, default=Path("runs/eval"))
    parser.add_argument("--seed", type=int, default=3100000)
    parser.add_argument("--trials", type=int, help="override number per wind for smoke tests")
    evaluate(**vars(parser.parse_args()))
