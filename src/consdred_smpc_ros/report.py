"""Compare simulated trajectory tracking with Table III of Wang and Boyle."""

import argparse
import csv
import json
from pathlib import Path

from .terminology import CONTROLLERS, external_force

# Successful flights, trials, tracking RMSE and constrained return. For display only.
PAPER = [(53, 60, 0.16, 18), (67, 80, 0.26, 33), (69, 80, 0.31, 40)]
COLOR = {"consdred": "#007665", "observer": "#ad5e05", "smpc": "#52637f", "pd": "#8a499c"}


def read(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def chart(data, duration, unit, xlabel):
    peak = max(max(series) for series in data.values())
    top = max(0.1, int(peak * 10 + 1) / 10)
    svg = [f'<svg viewBox="0 0 960 235" role="img" aria-label="{unit} by {xlabel}">']
    for i in range(5):
        y = 194 - i * 43
        svg.append(f'<path stroke="#dce4e6" d="M64 {y}H938"/>')
        svg.append(f'<text x="52" y="{y + 4}" text-anchor="end">{i * top / 4:.2f}</text>')
    for i in range(6):
        svg.append(
            f'<text x="{64 + 874 * i / 5}" y="217" text-anchor="middle">{duration * i / 5:g}</text>'
        )
    for key, series in reversed(list(data.items())):
        points = " ".join(
            f"{64 + (j + 1) * 874 / len(series):.1f},{194 - 172 * v / top:.2f}"
            for j, v in enumerate(series)
        )
        svg.append(
            f'<polyline points="{points}" fill="none" stroke="{COLOR[key]}" stroke-width="2.2"/>'
        )
    svg.append("</svg>")
    legend = "".join(f'<b style="color:{COLOR[k]}">{CONTROLLERS[k]}</b>' for k in data)
    return f'<div class="legend"><span>{unit} vs. {xlabel}</span>{legend}</div>' + "".join(svg)


def report(folder):
    rows = read(folder / "summary.csv")
    run = json.loads((folder / "run.json").read_text())
    table = []
    charts = []
    delta = []
    for case, (won, count, published, cost) in enumerate(PAPER, 1):
        case_rows = {r["method"]: r for r in rows if int(r["case"]) == case}
        m = case_rows["consdred"]
        rmse = float(m["rmse_success"]) if m["rmse_success"] else None
        diff = rmse - published if rmse is not None else None
        delta.append(diff)
        actual = f"{rmse:.4f}" if rmse is not None else "—"
        error = f"{diff:+.4f}" if diff is not None else "—"
        force = external_force(case)
        table.append(f"""<tr><th scope="row">{force}</th><td>{won}/{count}</td>
          <td>{int(m["successes"])}/{int(m["trials"])}</td>
          <td>{published:.2f}</td><td><strong>{actual}</strong></td><td>{error}</td>
          <td>{cost}</td><td>{float(m["constraint_all"]):.2f}</td></tr>""")
        series = {
            k: [float(r["error_m"]) for r in read(folder / f"F{case}_{k}.csv")]
            for k in CONTROLLERS
        }
        stats = "".join(
            f"<div><dt>{label}</dt><dd>{float(case_rows[k]['rmse_all']):.4f} m</dd></div>"
            for k, label in CONTROLLERS.items()
        )
        charts.append(
            f"<section><h2>{force} &nbsp; Tracking position error on the first trial</h2>"
            + chart(series, 12.5, "Position error (m)", "time (s)")
            + f"<h3>Mean RMSE over all {int(m['trials'])} trials per controller</h3>"
            + f"<dl>{stats}</dl></section>"
        )
    training = ""
    if (folder / "training.csv").is_file():
        records = read(folder / "training.csv")
        val = [float(r["val_rmse"]) for r in records]
        updates = sum(int(r["cost_updates"]) for r in records)
        training = (
            "<section><h2>ConsDRED training on the reconstructed trajectory</h2>"
            + chart(
                {"consdred": val},
                int(records[-1]["episodes"]),
                "Validation RMSE (m)",
                "training episode",
            )
            + f"<p>Of {int(records[-1]['updates']):,} policy updates, {updates:,} minimized "
            "the estimated constraint return. The validation set determined which actor "
            "to evaluate on the independent test set.</p></section>"
        )
    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ConsDRED-SMPC | Simulated trajectory tracking</title>
<style>
body{{max-width:1000px;margin:auto;background:#f1f5f5;font:16px/1.58 system-ui,sans-serif;color:#172f40;padding:32px 16px}}
section{{background:white;padding:18px 24px;margin:18px 0;border-radius:10px;break-inside:avoid}}
h1,h2,h3{{line-height:1.3;margin:6px 0 16px}}h1{{font-size:clamp(24px,4vw,33px);text-wrap:balance}}h2{{font-size:20px}}h3{{font-size:15px}}
p,.legend,dt{{font-size:14px;color:#486071}}strong,small,a{{color:#007665}}small{{font-weight:700}}
.legend{{display:flex;gap:4px 18px;flex-wrap:wrap;align-items:center;margin-bottom:6px}}
.legend b::before{{content:"";display:inline-block;width:18px;border-top:3px solid;vertical-align:middle;margin-right:5px}}
table{{width:100%;text-align:right;border-collapse:collapse;font-size:15px;font-variant-numeric:tabular-nums}}
th,td{{padding:8px;border-bottom:1px solid #dce4e6;white-space:nowrap}}
th:first-child{{text-align:left}}thead tr:first-child th[colspan]{{text-align:center;background:#f1f5f5}}
thead tr:nth-child(2) th{{text-align:right;font-size:13px;color:#486071}}
text{{font-size:13px;fill:#546675}}svg{{width:100%;display:block}}
dl{{display:grid;grid-template-columns:repeat(auto-fit,minmax(155px,1fr));gap:10px;margin:0 0 8px}}
dd{{margin:0;font-size:18px;font-variant-numeric:tabular-nums;font-weight:600}}
@media(max-width:600px){{section{{padding:12px}}dl{{grid-template-columns:1fr 1fr}}}}
</style>
</head>
<body>
<small>ConsDRED-SMPC &nbsp; / &nbsp; Quadrotor UAV tracking control</small>
<h1>Simulated trajectory tracking under programmatic external forces</h1>
<p>The controller uses the ConsDRED actor from episode {int(run["episode"])} to track a seven-waypoint reference trajectory.
The reconstructed scenario uses a simulated wind estimator and its own success criteria.
The results cover standalone simulation only.</p>
<section><h2>ConsDRED-SMPC compared with Table III</h2>
<div style="overflow-x:auto"><table>
<thead><tr><th rowspan="2">External force</th><th colspan="2">Successful flights</th>
<th colspan="3">Tracking RMSE (m)</th><th colspan="2">Constraint metrics</th></tr>
<tr><th>Paper</th><th>Simulation</th><th>Paper</th><th>Simulation</th><th>Difference</th>
<th>Published return</th><th>Mean violations</th></tr></thead>
<tbody>{"".join(table)}</tbody></table></div>
<p>We compute the root mean square error (RMSE) of position for each successful flight and average those values.
The difference is the simulated value minus the published value. A dash means that no flight succeeded.</p>
<p>Table III reports constrained returns. This simulation counts violations over all trials.
The geometry of the constrained unsafe zone and the flight duration affect the comparison.</p></section>
{training}{"".join(charts)}
<p>The mass-normalized external forces in the world frame are
{external_force(1)} = [0, 3, 0], {external_force(2)} = [−3, 3, 0] and
{external_force(3)} = [−4, 4, 0] m/s². The plots use 80 Hz samples. The statistics use 16 Hz samples.
The SMPC + wind estimate baseline uses the simulated wind estimator without the ConsDRED correction.</p>
<a href="https://doi.org/10.1109/TASE.2024.3432405">Wang and Boyle · IEEE Transactions on Automation Science and Engineering · Table III</a>
</body></html>
"""
    (folder / "report.html").write_text(html, encoding="utf-8")
    print(folder / "report.html")
    return delta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=Path("runs/eval"))
    report(**vars(parser.parse_args()))
