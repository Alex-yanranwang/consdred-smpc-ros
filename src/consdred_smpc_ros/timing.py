"""Sensitivity to the horizontal axis of the external disturbance zones in Figs. 5 and 6."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .evaluate import COUNTS, write_csv
from .holdout import (
    ARCHIVE,
    MEMORY,
    PLANT_SEED,
    SCALES,
    SENSOR_SEED,
    InnovationObserver,
    checkpoint,
    save_group,
    sha,
)
from .mpc import acados
from .rl.consdred_agent import load_actor
from .scenario import TIMES, WINDS
from .simulation import GRID, REF, Simulator

PROFILES = {name: (name, None) for name in ("spatial", "time", "arc")}
PROFILES.update(
    {f"{gate}_{sensor}": (gate, sensor) for sensor in MEMORY for gate in ("time", "arc")}
)
SEED = 3100000
NAME = "seed11"
BANDS = ARCHIVE / "figures/disturbance.json"


def schedules():
    bands = json.loads(BANDS.read_text())
    limits = np.mean([bands["figure5"], bands["figure6"]], axis=0) / bands["grid"]
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(REF[:, :3], axis=0), axis=1))]
    gates = {"spatial": None}
    for label, x in (("time", GRID / TIMES[-1]), ("arc", arc / arc[-1])):
        gates[label] = np.logical_or.reduce([(a <= x) & (x < b) for a, b in limits])
    return gates


def run(out):
    torch.set_num_threads(1)
    actor = load_actor(checkpoint(NAME))

    def policy(obs):
        return actor(torch.from_numpy(obs)).numpy()

    out.mkdir(parents=True, exist_ok=True)
    sim = Simulator()
    gates = schedules()
    epochs = {
        k: (np.flatnonzero(np.diff(v.astype(int))) + 1).tolist()
        for k, v in gates.items()
        if v is not None
    }
    meta = dict(
        kind="Synthetic timing sensitivity study",
        seed_plus_case=SEED,
        crossed_plant_seed_plus_case=PLANT_SEED,
        crossed_sensor_seed_plus_case=SENSOR_SEED,
        crossed_axis_scales_mps2=SCALES.tolist(),
        crossed_memory=MEMORY,
        actor_sha256=sha(checkpoint(NAME)),
        bands_sha256=sha(BANDS),
        transitions_at_80_hz=epochs,
        solver="ACADOS dense HPIPM" if acados.enabled() else "portable",
    )
    rows = []
    for case, (wind, count) in enumerate(zip(WINDS, COUNTS), 1):
        for profile, (gate, sensor) in PROFILES.items():
            observer = None
            seed = SEED + case
            if sensor is not None:
                observer = InnovationObserver(count, SENSOR_SEED + case, MEMORY[sensor])
                seed = PLANT_SEED + case
            telemetry = {}
            m, _, _ = sim.run(
                np.tile(wind, (count, 1)),
                seed,
                observer=observer,
                policy=policy,
                telemetry=telemetry,
                force_gate=gates[gate],
            )
            rows.extend(save_group(out, case, profile, NAME, m, telemetry))
            print(case, profile, int(m["success"].sum()), count, flush=True)
    write_csv(out / "trials.csv", rows)
    (out / "protocol.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/timing"))
    run(parser.parse_args().out)
