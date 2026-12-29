import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from numpy.testing import assert_allclose

from consdred_smpc_ros.report import report
from consdred_smpc_ros.table_iii import METRICS, PUBLISHED, compare

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def test_archived_metrics_are_derived_from_rollouts(tmp_path):
    trials = read(RESULTS / "trials.csv")
    assert len(trials) == 4 * (60 + 80 + 80)
    with np.load(RESULTS / "samples.npz", allow_pickle=False) as samples:
        for row in read(RESULTS / "summary.csv"):
            selected = [
                r for r in trials if (r["case"], r["method"]) == (row["case"], row["method"])
            ]
            assert len(selected) == int(row["trials"]) == (60, 80, 80)[int(row["case"]) - 1]
            prefix = f"F{row['case']}_{row['method']}"
            errors = samples[prefix + "_error"]
            counts = samples[prefix + "_violations"]
            assert len(errors) == len(selected) == len(counts)
            for i, r in enumerate(selected):
                n = int(r["samples"])
                assert 0 < n <= 720 and n / 16 == float(r["time_s"])
                assert not errors[i, n:].any() and not counts[i, n:].any()
                assert not (r["crashed"] == "True" and r["success"] == "True")
                assert_allclose(np.sqrt(np.mean(errors[i, :n] ** 2)), float(r["rmse"]))
                assert_allclose(np.sum(errors[i, :n]), float(r["sum_error"]))
                assert_allclose(counts[i].sum(0), [float(r["envelope"]), float(r["zone"])])
                assert_allclose(
                    (0.998 ** np.arange(n)) @ counts[i, :n].sum(1),
                    float(r["discounted_constraint"]),
                )
            success = [r for r in selected if r["success"] == "True"]
            assert len(success) == int(row["successes"])
            for key in METRICS:
                assert_allclose(
                    np.mean([float(r[key]) for r in selected]), float(row[key + "_all"])
                )
                if success:
                    values = [float(r[key]) for r in success]
                    assert_allclose(np.mean(values), float(row[key + "_success"]))
                    assert_allclose(np.var(values), float(row[key + "_var_success"]))
                else:
                    assert not row[key + "_success"] and not row[key + "_var_success"]
            trace = RESULTS / (prefix + ".csv")
            values = np.loadtxt(trace, delimiter=",", skiprows=1)
            diff = values[4::5, 1:4] - values[4::5, 4:7]
            assert len(diff) == int(selected[0]["samples"])
            assert_allclose(np.linalg.norm(diff, axis=1), errors[0, : len(diff)], atol=2e-7)
            (tmp_path / trace.name).write_bytes(trace.read_bytes())
    for name in ("run.json", "summary.csv", "training.csv"):
        (tmp_path / name).write_bytes((RESULTS / name).read_bytes())
    diffs = report(tmp_path)
    assert len(diffs) == len(PUBLISHED)
    for file in ("report.html", "table_iii.csv"):
        assert (RESULTS / file).read_bytes() == (tmp_path / file).read_bytes()


def test_missing_and_unmatched_values_stay_blank(tmp_path):
    rows = read(RESULTS / "summary.csv")
    output = compare(rows, tmp_path / "comparison.csv")
    assert len(output) == 27 * 10
    for row in output:
        if row["controller"] in ("GP-SMPC", "SMPC + VID-Fusion"):
            assert row["simulated"] is row["delta"] is None
        if row["controller"] == "SMPC" and row["case"] == 3 and row["metric"] == "rmse_mean":
            assert row["paper"] is row["delta"] is None
        if row["delta"] is not None:
            assert_allclose(row["delta"], row["simulated"] - row["paper"])


def test_full_training_and_selection():
    validation = read(RESULTS / "validation.csv")
    winners = [row for row in validation if row["selected"] == "True"]
    assert len(winners) == 1
    run = json.loads((RESULTS / "run.json").read_text())
    assert int(winners[0]["seed"]) == run["training_seed"]
    assert run["counts"] == [60, 80, 80]
    assert run["config"]["horizon"] == 20
    assert run["config"]["optimizer"] == "sgd"
    for row in validation:
        directory = RESULTS / "variants" / ("seed" + row["seed"])
        checkpoint = directory / "actor.pt"
        model = torch.load(checkpoint, map_location="cpu", weights_only=True)
        log = read(directory / "training.csv")
        assert len(log) == model["episode"] == 1000
        assert model["seed"] == int(row["seed"])
        assert model["updates"] == int(log[-1]["updates"]) == 199873
        assert all(int(r["updates"]) == i * 200 - 127 for i, r in enumerate(log, 1))
        if row["selected"] == "True":
            assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == run["sha256"]
            assert (directory / "trials.csv").read_bytes() == (
                RESULTS / "trials.csv"
            ).read_bytes()


def test_optimizer_ablations_and_stopping_sensitivity():
    for method in ("seed", "adam"):
        for seed in (7, 11, 23):
            path = RESULTS / "variants" / f"{method}{seed}"
            run = json.loads((path / "run.json").read_text())
            assert run["training_seed"] == seed
            assert run["config"]["optimizer"] == ("sgd" if method == "seed" else method)
            assert run["updates"] == 199873
            assert run["acados_retries"] == 0
            assert hashlib.sha256((path / "actor.pt").read_bytes()).hexdigest() == run["sha256"]
            assert len(read(path / "trials.csv")) == 880
    sensitivity = read(RESULTS / "sensitivity.csv")
    for row in read(RESULTS / "summary.csv"):
        if row["method"] == "consdred":
            cases = [s for s in sensitivity if s["case"] == row["case"]]
            assert [float(s["radius_m"]) for s in cases] == [0.1, 0.15, 0.3]
            assert cases[1]["rmse_success"] == row["rmse_success"]
            assert cases[1]["successes"] == row["successes"]
            assert (
                int(cases[0]["successes"])
                <= int(row["successes"])
                <= int(cases[2]["successes"])
            )


def test_diagnostic_profiles_exclude_failures():
    with np.load(RESULTS / "profiles.npz", allow_pickle=False) as profiles:
        for row in read(RESULTS / "summary.csv"):
            key = f"F{row['case']}_{row['method']}"
            if int(row["successes"]) == 0:
                assert key + "_mean" not in profiles
            else:
                for suffix in ("_mean", "_var"):
                    series = profiles[key + suffix]
                    assert series.shape == (1100,)
                    assert np.all(np.isfinite(series)) and np.all(series >= 0)
