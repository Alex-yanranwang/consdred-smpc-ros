"""Independent checks for digitized and generated data."""

import json

import numpy as np
import pytest

from consdred_smpc_ros import audit, timing
from consdred_smpc_ros.holdout import ARCHIVE, MEMORY, SCALES, InnovationObserver


def test_stationary_scales_and_memory():
    for rho in MEMORY.values():
        observer = InnovationObserver(30000, 2468, rho)
        zeros = np.zeros_like(observer.estimate)
        observer.sample(zeros, zeros, 1 / 16)
        first = observer.estimate.copy()
        observer.sample(zeros, zeros, 1 / 16)
        second = observer.estimate
        np.testing.assert_allclose(np.std(second, axis=0), SCALES, rtol=0.025)
        np.testing.assert_allclose((first * second).mean(axis=0) / SCALES**2, rho, atol=0.03)
        if rho == 1:
            np.testing.assert_array_equal(first, second)


def test_digitization_calibration_and_gate():
    curves = audit.read(ARCHIVE / "figures/curves.csv")
    spec = json.loads((ARCHIVE / "figures/calibration.json").read_text())
    bands = json.loads(timing.BANDS.read_text())
    assert len(curves) == 2200
    for fig in ("5", "6"):
        p = spec[fig]
        err = np.array([float(r["error_m"]) for r in curves if r["figure"] == fig])
        assert len(err) == 1100 and (err >= 0).all()
        rms = np.sqrt(np.mean(err**2))
        assert np.isclose(rms, p["rms_of_trace_m"])
        assert p["lower_two_px_m"] < rms < p["upper_two_px_m"]
        calc = (np.array(p["disturbance_columns"]) - p["x_intercept_px"]) / p["x_step_px"]
        np.testing.assert_allclose(calc, bands["figure" + fig])
        assert p["missing_nearest_column"] < 0.02 * len(err)
    schedules = timing.schedules()
    assert schedules["spatial"] is None
    for k in ("time", "arc"):
        gate = schedules[k]
        assert not gate[0] and not gate[-1] and np.count_nonzero(np.diff(gate)) == 4
    assert not np.array_equal(schedules["time"], schedules["arc"])


def test_reject_invalid_termination_and_tampered_metric():
    folder = ARCHIVE / "holdout"
    row = audit.read(folder / "trials.csv")[0]
    with np.load(folder / "F1_unused_smpc.npz", allow_pickle=False) as f:
        n = f["offsets"][1]
        m, r = f["motion"][:n], f["residual"][:n]
        audit.check_trial(row, m, r, 0)
        with pytest.raises(ValueError, match="success"):
            audit.check_trial(dict(row, success="False"), m, r, 0)
        with pytest.raises(ValueError, match="metric"):
            audit.check_trial(dict(row, rmse="0.0"), m, r, 0)
        with pytest.raises(ValueError, match="premature"):
            audit.check_trial(dict(row, samples=n - 1), m[:-1], r[:-1], 0)


@pytest.mark.parametrize(
    "study,count,validator",
    [("holdout", 4840, audit.load), ("timing", 1980, audit.verify_timing)],
)
def test_all_saved_trajectories(study, count, validator):
    folder = ARCHIVE / study
    groups, _ = validator(folder)
    assert sum(map(len, groups.values())) == count
    rows = audit.read(folder / "summary.csv")
    assert len(rows) == len(groups)
    for row in rows:
        key = int(row["case"]), row["profile"], row["controller"]
        for k, v in audit.stats(groups[key]).items():
            if v is None:
                assert not row[k]
            else:
                np.testing.assert_allclose(float(row[k]), v, rtol=1e-9, atol=1e-11)
    backend = audit.read(folder / "backend.csv")
    assert sum(int(r["attempts"]) for r in backend) == count
    assert all(int(r["event_mismatches"]) == 0 for r in backend)
    assert max(float(r["max_abs_rmse_difference_m"]) for r in backend) < 1e-6


def test_paper_reductions_and_moments():
    rows = audit.read(ARCHIVE / "holdout/paper_reductions.csv")
    assert len(rows) == 12
    for row in rows:
        if row["case"] == "3":
            assert not row["gp_smpc"] and not row["reduction_pct"]
        else:
            value = 100 * (1 - float(row["consdred"]) / float(row["gp_smpc"]))
            assert np.isclose(float(row["reduction_pct"]), value)
            assert float(row["min_rounding_pct"]) < value < float(row["max_rounding_pct"])
    for row in audit.read(ARCHIVE / "holdout/common_grid_bound.csv"):
        assert int(row["max_possible_common_samples"]) < 1100
        assert row["possible_1100_by_bound"] == "False"
