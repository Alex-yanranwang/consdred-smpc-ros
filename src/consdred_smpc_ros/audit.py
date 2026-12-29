"""Recompute flight metrics from trajectory files before comparing with the paper."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from . import timing
from .evaluate import COUNTS, write_csv
from .holdout import (
    ACTORS,
    ARCHIVE,
    COLUMNS,
    MEMORY,
    PLANT_SEED,
    SCALES,
    SENSOR_SEED,
    checkpoint,
    groups,
    sha,
)
from .scenario import POINTS, RATE, TIMES, WINDS, WORLD, reference
from .simulation import GOAL_RADIUS, TIMEOUT
from .table_iii import METHODS, METRICS, PUBLISHED

N = int(RATE * TIMEOUT)
T = np.arange(1, N + 1) / RATE
REF = reference(T)[:, :3]
GRID = np.linspace(0, 1, 1100)
PRIMARY = "seed11"


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_trial(row, motion, residual, strike):
    """Independent reduction at 16 Hz, using the logged 80 Hz collapse event."""
    n = len(motion)
    require(0 < n <= N and n == int(row["samples"]), "duration discrepancy")
    require(np.isfinite(motion).all() and np.isfinite(residual).all(), "nonfinite record")
    p, speed = motion[:, :3], motion[:, 3]
    require((speed >= 0).all(), "negative speed")
    distance = np.linalg.norm(p - POINTS[-1], axis=1)
    entered = (T[:n] >= TIMES[-2]) & (distance <= GOAL_RADIUS)
    ok = bool(entered[-1] and not strike)
    require(not entered[:-1].any(), "continued after arrival")
    require(ok or strike or n == N, "premature termination")
    require(not strike or 5 * (n - 1) < strike <= 5 * n, "collapse time discrepancy")
    require(
        strike == int(row["strike_tick"]) and str(bool(strike)) == row["crashed"],
        "collapse discrepancy",
    )
    require(str(ok) == row["success"], "success discrepancy")
    envelope = ((p < 0) | (p > WORLD)).any(axis=1) | (speed > 12)
    y = p[:, 1]
    lateral = p[:, 0] - (1.96 + (3.60 - 1.96) * (y - 1.13) / (3.11 - 1.13))
    zone = (1.13 < y) & (y < 3.11) & (0 < lateral) & (lateral < 1.28)
    discounted = (envelope.astype(float) + zone) @ (0.998 ** np.arange(n))
    err = np.linalg.norm(p - REF[:n], axis=1)
    expected = [
        n / RATE,
        np.sqrt(np.mean(err**2)),
        err.sum(),
        envelope.sum(),
        zone.sum(),
        discounted,
    ]
    actual = [
        float(row[k])
        for k in ("time_s", "rmse", "sum_error", "envelope", "zone", "discounted_constraint")
    ]
    require(np.allclose(expected, actual, rtol=1e-10, atol=1e-11), "flight metric discrepancy")
    rms = np.sqrt(np.mean(residual.astype(float) ** 2, axis=0))
    require(
        np.allclose(rms, [float(row["sensor_" + k]) for k in "xyz"], rtol=2e-7, atol=1e-9),
        "sensor discrepancy",
    )
    return err


def load(out):
    protocol = json.loads((out / "protocol.json").read_text())
    for key, expected in {
        "counts": list(COUNTS),
        "external_forces_mps2": WINDS.tolist(),
        "hz": RATE,
        "columns": list(COLUMNS),
        "selected": PRIMARY,
        "axis_scales_mps2": SCALES.tolist(),
        "memory": MEMORY,
        "plant_seed_plus_case": PLANT_SEED,
        "sensor_seed_plus_case": SENSOR_SEED,
        "actors_sha256": {k: sha(checkpoint(k)) for k in ACTORS},
    }.items():
        require(protocol[key] == expected, f"protocol mismatch for {key}")
    return verify_groups(out, list(groups()))


def verify_groups(out, group_list):
    data, profiles = {}, {}
    trials = read(out / "trials.csv")
    expected_files = set()
    cursor = 0
    for case, count in enumerate(COUNTS, 1):
        for profile, name in group_list:
            file = out / f"F{case}_{profile}_{name}.npz"
            expected_files.add(file)
            rows = trials[cursor : cursor + count]
            cursor += count
            require(len(rows) == count, "missing trials")
            with np.load(file, allow_pickle=False) as f:
                cuts, motion, residual, strikes = (
                    f[k] for k in ("offsets", "motion", "residual", "strike_tick")
                )
            require(
                cuts.shape == (count + 1,)
                and cuts[0] == 0
                and cuts[-1] == len(motion)
                and motion.shape == (len(motion), 4)
                and residual.shape == (len(motion), 3)
                and strikes.shape == (count,),
                "invalid trajectory archive",
            )
            for j, row in enumerate(rows):
                require(
                    (int(row["case"]), row["profile"], row["controller"], int(row["trial"]))
                    == (case, profile, name, j + 1),
                    "trial order mismatch",
                )
                span = slice(cuts[j], cuts[j + 1])
                err = check_trial(row, motion[span], residual[span], strikes[j])
                if case == 1 and name == PRIMARY and row["success"] == "True":
                    profiles.setdefault(profile, []).append(
                        np.interp(GRID, np.linspace(0, 1, len(err)), err)
                    )
            data[case, profile, name] = rows
    require(
        len(trials) == cursor and set(out.glob("*.npz")) == expected_files,
        "unexpected trial or file",
    )
    return data, profiles


def stats(rows):
    ok = np.array([r["success"] == "True" for r in rows])
    n = len(ok)
    hits = int(ok.sum())
    ci = binomtest(hits, n).proportion_ci(method="wilson")
    result = dict(
        trials=n,
        successes=hits,
        crashes=sum(r["crashed"] == "True" for r in rows),
        success_rate=hits / n,
        wilson_low=ci.low,
        wilson_high=ci.high,
    )
    for k in METRICS:
        v = np.array([float(r[k]) for r in rows])
        result[k + "_all"] = v.mean()
        result[k + "_mean"] = v[ok].mean() if hits else None
        result[k + "_var"] = v[ok].var() if hits else None
    for k in ("sensor_x", "sensor_y", "sensor_z"):
        result[k + "_rms"] = np.sqrt(
            np.average(
                [float(r[k]) ** 2 for r in rows], weights=[int(r["samples"]) for r in rows]
            )
        )
    return result


def paired(a, b, seed):
    """Resample matched, jointly successful flights. Keep success discordances separately."""
    ok_a, ok_b = [np.array([r["success"] == "True" for r in g]) for g in (a, b)]
    both = ok_a & ok_b
    result = dict(
        pairs=len(a),
        both=int(both.sum()),
        actor_only=int((ok_a & ~ok_b).sum()),
        baseline_only=int((~ok_a & ok_b).sum()),
        neither=int((~ok_a & ~ok_b).sum()),
        delta_m=None,
        ci_low_m=None,
        ci_high_m=None,
    )
    if both.any():
        delta = np.array([float(x["rmse"]) - float(y["rmse"]) for x, y in zip(a, b)])[both]
        result["delta_m"] = delta.mean()
        if len(delta) > 1:
            draw = np.random.default_rng(seed).choice(delta, (10000, len(delta)))
            result["ci_low_m"], result["ci_high_m"] = np.quantile(draw.mean(1), [0.025, 0.975])
    return result


def table_checks(out, summary):
    """All reference values enter here, downstream of simulation and verification."""
    claims, moments, differences = [], [], []
    for case, (n, block) in enumerate(PUBLISHED, 1):
        target = block[METHODS.index("ConsDRED-SMPC")]
        gp = block[METHODS.index("GP-SMPC")]
        for i, key in enumerate(METRICS):
            j = 1 + 2 * i
            num = target[j]
            den = gp[j] if len(gp) > 1 else None
            h = 0.5 if i == 3 else 0.005
            claims.append(
                dict(
                    case=case,
                    metric=key,
                    consdred=num,
                    gp_smpc=den,
                    reduction_pct=100 * (1 - num / den) if den else None,
                    min_rounding_pct=100 * (1 - (num + h) / (den - h)) if den else None,
                    max_rounding_pct=100 * (1 - (num - h) / (den + h)) if den else None,
                )
            )
        # A sum of nonnegative distances S and their RMS R obey S^2 >= k R^2.
        # Use the most permissive rounding and variance conventions on each side.
        upper = (target[3] + 0.005) ** 2 + target[4] + 0.005
        lower = (target[5] - 0.005) ** 2 + (target[6] - 0.0005) * (target[0] - 1) / target[0]
        moments.append(
            dict(
                case=case,
                successes=target[0],
                sum_second_moment_upper=upper,
                rmse_second_moment_lower=lower,
                max_possible_common_samples=int(upper / lower),
                possible_1100_by_bound=upper >= 1100 * lower,
            )
        )
        for r in summary:
            if r["case"] != case or r["controller"] != PRIMARY:
                continue
            keys = [
                "successes",
                *(k + "_" + suffix for k in METRICS for suffix in ("mean", "var")),
            ]
            for k, p in zip(keys, target):
                val = r[k]
                differences.append(
                    dict(
                        case=case,
                        profile=r["profile"],
                        trials=n,
                        metric=k,
                        published=p,
                        simulated=val,
                        delta=val - p if val is not None else None,
                        proxy=k.startswith(("sum_error", "discounted_constraint")),
                    )
                )
    write_csv(out / "paper_reductions.csv", claims)
    write_csv(out / "common_grid_bound.csv", moments)
    write_csv(out / "differences.csv", differences)


def training_checks(out):
    rows = []
    for name in ACTORS:
        log = np.genfromtxt(checkpoint(name).parent / "training.csv", delimiter=",", names=True)
        rows.append(
            dict(
                controller=name,
                episodes=len(log),
                updates=int(log["updates"][-1]),
                positive_reward_estimate_episodes=int((log["predicted_reward"] > 0).sum()),
                last_reward_estimate=log["predicted_reward"][-1],
                max_envelope_count=log["envelope"].max(),
                max_zone_count=log["zone"].max(),
                peak_episode_mean_envelope_estimate=log["predicted_envelope"].max(),
                peak_episode_mean_zone_estimate=log["predicted_zone"].max(),
                constraint_updates=int(log["cost_updates"].sum()),
            )
        )
    write_csv(out / "training_checks.csv", rows)


def verify_timing(out):
    protocol = json.loads((out / "protocol.json").read_text())
    require(protocol["actor_sha256"] == sha(checkpoint(PRIMARY)), "actor mismatch")
    require(protocol["bands_sha256"] == sha(timing.BANDS), "band source mismatch")
    require(protocol["seed_plus_case"] == timing.SEED, "timing seed mismatch")
    require(
        protocol["crossed_plant_seed_plus_case"] == PLANT_SEED
        and protocol["crossed_sensor_seed_plus_case"] == SENSOR_SEED
        and protocol["crossed_axis_scales_mps2"] == SCALES.tolist()
        and protocol["crossed_memory"] == MEMORY,
        "observer protocol mismatch",
    )
    for key, gate in timing.schedules().items():
        if gate is not None:
            transitions = (np.flatnonzero(np.diff(gate.astype(int))) + 1).tolist()
            require(protocol["transitions_at_80_hz"][key] == transitions, "timing mismatch")
    data, profiles = verify_groups(out, [(p, PRIMARY) for p in timing.PROFILES])
    original = [r for r in read(ARCHIVE / "trials.csv") if r["method"] == "consdred"]
    replica = [r for i in range(1, 4) for r in data[i, "spatial", PRIMARY]]
    require(len(replica) == len(original), "spatial control count mismatch")
    for old, new in zip(original, replica):
        require(
            all(new[k] == old[k] for k in ("case", "trial", "success", "samples")),
            "spatial control mismatch",
        )
        require(abs(float(new["rmse"]) - float(old["rmse"])) < 1e-7, "spatial RMSE mismatch")
    return data, profiles


def crosscheck(out, other, validator, primary):
    secondary, _ = validator(other)
    a, b = [
        json.loads((folder / "protocol.json").read_text())["solver"] for folder in (out, other)
    ]
    require(a != b, "expected two different solvers")
    records = []
    for key, rows in primary.items():
        pairs = list(zip(rows, secondary[key]))
        fields = ("success", "crashed", "strike_tick", "samples", "envelope", "zone")
        mismatches = sum(any(x[k] != y[k] for k in fields) for x, y in pairs)
        delta = max(abs(float(x["rmse"]) - float(y["rmse"])) for x, y in pairs)
        records.append(
            dict(
                case=key[0],
                profile=key[1],
                controller=key[2],
                solver_a=a,
                solver_b=b,
                attempts=len(rows),
                event_mismatches=mismatches,
                max_abs_rmse_difference_m=delta,
            )
        )
    write_csv(out / "backend.csv", records)
    print(
        "Event mismatches:",
        sum(r["event_mismatches"] for r in records),
        "Maximum RMSE difference:",
        max(r["max_abs_rmse_difference_m"] for r in records),
    )


def audit(out, against=None):
    is_timing = (
        json.loads((out / "protocol.json").read_text())["kind"]
        == "Synthetic timing sensitivity study"
    )
    validator = verify_timing if is_timing else load
    data, profiles = validator(out)
    if against is not None:
        crosscheck(out, against, validator, data)
    summary = [
        dict(case=c, profile=p, controller=k, **stats(rows)) for (c, p, k), rows in data.items()
    ]
    write_csv(out / "summary.csv", summary)
    if is_timing:
        pairs = [
            dict(
                case=c,
                profile=p,
                actor=PRIMARY,
                baseline=baseline,
                **paired(data[c, p, PRIMARY], data[c, baseline, PRIMARY], 7100000 + c * 10 + i),
            )
            for c in range(1, 4)
            for i, (p, baseline) in enumerate(
                [
                    ("time", "spatial"),
                    ("arc", "spatial"),
                    *((f"arc_{k}", f"time_{k}") for k in MEMORY),
                ]
            )
        ]
        write_csv(out / "paired.csv", pairs)
    else:
        pairs = []
        for case in range(1, 4):
            for profile in MEMORY:
                for p, k in (("unused", "smpc"), (profile, "observer")):
                    pairs.append(
                        dict(
                            case=case,
                            profile=profile,
                            actor=PRIMARY,
                            baseline=k,
                            **paired(
                                data[case, profile, PRIMARY],
                                data[case, p, k],
                                6100000 + len(pairs),
                            ),
                        )
                    )
        write_csv(out / "paired.csv", pairs)
        training_checks(out)
    table_checks(out, summary)
    curves = read(ARCHIVE / "figures/curves.csv")
    mean_curves = {key: np.mean(array, axis=0) for key, array in profiles.items()}
    for fig in ("5", "6"):
        rows = [r for r in curves if r["figure"] == fig]
        require(
            [int(r["plot_index"]) for r in rows] == list(range(1, 1101)), "figure grid mismatch"
        )
        mean_curves["figure_" + fig] = np.array([float(r["error_m"]) for r in rows])
    write_csv(
        out / "profile_comparison.csv",
        [
            dict(index=i + 1, **{k: v[i] for k, v in mean_curves.items()})
            for i in range(len(GRID))
        ],
    )
    print(f"Verified {sum(map(len, data.values()))} trials in {len(data)} groups.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", nargs="?", type=Path, default=Path("runs/holdout"))
    parser.add_argument("--against", type=Path)
    args = parser.parse_args()
    audit(args.out, args.against)
