"""Paired synthetic assessment of uncertainty in the external force estimate."""

import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import scipy
import torch

from .evaluate import COUNTS, write_csv
from .mpc import acados
from .rl.consdred_agent import load_actor
from .scenario import RATE, WINDS
from .simulation import Simulator

# Ding et al., VID-Fusion, Fig. 4. Per-axis roped-flight RMSE, in m/s².
# Zero mean, independence, normality and memory are sensitivity assumptions.
SCALES = np.array([0.488, 0.751, 0.442])
MEMORY = {"white": 0.0, "filtered": 0.65, "bias": 1.0}
ACTORS = ("seed7", "seed11", "seed23", "adam7", "adam11", "adam23")
PLANT_SEED = 4100000
SENSOR_SEED = 5100000
ARCHIVE = Path(__file__).resolve().parents[2] / "results"
COLUMNS = ("x", "y", "z", "speed", "ex", "ey", "ez")


class InnovationObserver:
    """Noisy velocity/thrust innovation using only the preceding sample interval."""

    def __init__(self, count, seed, rho):
        self.rng = np.random.default_rng(seed)
        self.rho = rho
        self.estimate = np.zeros((count, 3))
        self.noise = None

    def sample(self, delta_v, commanded_delta_v, dt):
        z = self.rng.standard_normal(self.estimate.shape) * SCALES
        if self.noise is None:
            self.noise = z
        else:
            self.noise = self.rho * self.noise + np.sqrt(1 - self.rho**2) * z
        self.estimate = (delta_v - commanded_delta_v) / dt + self.noise


def groups():
    yield "unused", "smpc"
    for profile in MEMORY:
        for name in ("observer", *ACTORS):
            yield profile, name


def checkpoint(name):
    return ARCHIVE / "variants" / name / "actor.pt"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_group(out, case, profile, name, m, telemetry):
    rows = []
    raw = telemetry["trajectory"]
    end = np.r_[0, np.cumsum(m["samples"])]
    valid = np.arange(raw.shape[1]) < m["samples"][:, None]
    values = raw[valid]
    # Preserve double precision for geometry. Residuals are diagnostic only.
    np.savez_compressed(
        out / f"F{case}_{profile}_{name}.npz",
        offsets=end,
        motion=values[:, :4],
        residual=values[:, 4:].astype(np.float32),
        strike_tick=telemetry["strike_tick"],
    )
    for j, n in enumerate(m["samples"]):
        rms = np.sqrt(np.mean(raw[j, :n, 4:] ** 2, axis=0))
        rows.append(
            dict(
                case=case,
                profile=profile,
                controller=name,
                trial=j + 1,
                strike_tick=int(telemetry["strike_tick"][j]),
                **{
                    k: m[k][j].item()
                    for k in (
                        "success",
                        "crashed",
                        "samples",
                        "time_s",
                        "rmse",
                        "sum_error",
                        "envelope",
                        "zone",
                        "discounted_constraint",
                        "active_qps",
                    )
                },
                **dict(zip(("sensor_x", "sensor_y", "sensor_z"), rms)),
            )
        )
    return rows


def run(out):
    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=True)
    actors = {k: load_actor(checkpoint(k)) for k in ACTORS}
    if sha(checkpoint("seed11")) != sha(ARCHIVE.parent / "models/actor.pt"):
        raise ValueError("The reference policy must match the archived validation choice")
    sim = Simulator()
    manifest = dict(
        kind="Synthetic observer sensitivity study",
        sources=[
            "https://arxiv.org/pdf/2011.03993#page=5",
            "https://doi.org/10.1109/TASE.2024.3432405",
        ],
        external_forces_mps2=WINDS.tolist(),
        counts=COUNTS,
        hz=RATE,
        plant_seed_plus_case=PLANT_SEED,
        sensor_seed_plus_case=SENSOR_SEED,
        axis_scales_mps2=SCALES.tolist(),
        memory=MEMORY,
        selected="seed11",
        actors_sha256={k: sha(checkpoint(k)) for k in actors},
        solver="ACADOS dense HPIPM" if acados.enabled() else "portable",
        columns=COLUMNS,
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        torch=torch.__version__,
    )
    rows = []
    for case, (wind, count) in enumerate(zip(WINDS, COUNTS), 1):
        for profile, name in groups():
            mode = "consdred" if name in actors else name
            observer = InnovationObserver(count, SENSOR_SEED + case, MEMORY.get(profile, 0.0))
            telemetry = {}

            def policy(obs):
                return actors[name](torch.from_numpy(obs)).numpy()

            m, _, _ = sim.run(
                np.tile(wind, (count, 1)),
                PLANT_SEED + case,
                mode=mode,
                policy=policy,
                observer=observer,
                telemetry=telemetry,
            )
            rows.extend(save_group(out, case, profile, name, m, telemetry))
            print(case, profile, name, int(m["success"].sum()), "/", count, flush=True)
    write_csv(out / "trials.csv", rows)
    manifest["acados_retries"] = sim.ctrl.xy.retries + sim.ctrl.z.retries
    (out / "protocol.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/holdout"))
    run(parser.parse_args().out)
