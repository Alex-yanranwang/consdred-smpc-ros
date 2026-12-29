import csv
from pathlib import Path

import numpy as np

from consdred_smpc_ros.report import PAPER, report

ROOT = Path(__file__).resolve().parents[1]


def test_archived_metrics_are_derived_from_rollouts(tmp_path):
    folder = ROOT / "results"
    with (folder / "trials.csv").open() as f:
        trials = list(csv.DictReader(f))
    assert len(trials) == 4 * (60 + 80 + 80)
    with (folder / "summary.csv").open() as f:
        for row in csv.DictReader(f):
            selected = [
                r for r in trials if (r["case"], r["method"]) == (row["case"], row["method"])
            ]
            assert len(selected) == int(row["trials"])
            success = [float(r["rmse"]) for r in selected if r["success"] == "True"]
            assert len(success) == int(row["successes"])
            if success:
                np.testing.assert_allclose(np.mean(success), float(row["rmse_success"]))
            else:
                assert not row["rmse_success"]
            trace = folder / f"F{row['case']}_{row['method']}.csv"
            values = np.loadtxt(trace, delimiter=",", skiprows=1)
            diff = values[4::5, 1:4] - values[4::5, 4:7]
            np.testing.assert_allclose(
                np.sqrt(np.mean((diff**2).sum(1))), float(selected[0]["rmse"]), atol=1.0e-7
            )
            (tmp_path / trace.name).write_bytes(trace.read_bytes())
    for name in ("run.json", "summary.csv", "training.csv"):
        (tmp_path / name).write_bytes((folder / name).read_bytes())
    diffs = report(tmp_path)
    assert len(diffs) == len(PAPER)
    assert (folder / "report.html").read_bytes() == (tmp_path / "report.html").read_bytes()
