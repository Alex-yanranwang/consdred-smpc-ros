"""Render an offline comparison of the audited Table III experiments."""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results"
LABELS = {"white": "Independent", "filtered": "Correlated", "bias": "Constant bias"}
COLORS = ["#176861", "#2d5db2", "#864c92"]
FORCES = ("[0, 3, 0]", "[−3, 3, 0]", "[−4, 4, 0]")


def read(name):
    with (ROOT / name).open(newline="") as f:
        return list(csv.DictReader(f))


def plot():
    curves = read("holdout/profile_comparison.csv")
    series = [
        ("figure_5", "Fig. 5 · summary", "#172e3e", ""),
        ("figure_6", "Fig. 6 · one run", "#b44d17", "7 4"),
    ]
    series.extend((k, LABELS[k], c, "") for k, c in zip(LABELS, COLORS))
    svg = [
        '<svg viewBox="0 0 940 364" role="img" aria-label="First force position error in metres across 1100 sample indices">'
    ]
    for j in range(5):
        y = 302 - 59 * j
        svg.append(
            f'<path d="M62 {y}H916" stroke="#d9e4ea"/><text x="20" y="{y + 5}">{j / 10:.1f}</text>'
        )
    for j in (1, 275, 550, 825, 1100):
        x = 62 + 854 * (j - 1) / 1099
        svg.append(f'<text x="{x:.2f}" y="325" text-anchor="middle">{j}</text>')
    for j, (k, label, color, dash) in enumerate(series):
        x = [23, 224, 442, 616, 787][j]
        points = " ".join(
            f"{62 + 854 * i / 1099:.2f},{302 - 590 * float(r[k]):.2f}"
            for i, r in enumerate(curves)
        )
        svg.append(
            f'<path d="M{x} 21h23" stroke="{color}" stroke-width="3" stroke-dasharray="{dash or "none"}"/><text x="{x + 29}" y="26">{label}</text>'
        )
        svg.append(
            f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2.4" stroke-dasharray="{dash or "none"}"><title>{label}</title></polyline>'
        )
    svg.append(
        '<text x="490" y="354" text-anchor="middle">Plot index · simulation resampled in normalized elapsed time</text></svg>'
    )
    return "".join(svg)


def build():
    studies = ("holdout", "timing")
    data = {s: read(s + "/summary.csv") for s in studies}
    runs = sum(int(r["trials"]) for rows in data.values() for r in rows)
    backend = [r for s in studies for r in read(s + "/backend.csv")]
    disagreements = sum(int(r["event_mismatches"]) for r in backend)
    failures = sum(
        int(r["trials"]) - int(r["successes"]) for rows in data.values() for r in rows
    )
    collapses = sum(int(r["crashes"]) for rows in data.values() for r in rows)
    panel = json.loads((ROOT / "figures/calibration.json").read_text())
    title = "Tracking under programmatic external forces"
    parts = [
        """<!DOCTYPE html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Table III | ConsDRED-SMPC</title>
<style>
*{box-sizing:border-box}body{font:16px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;background:#f4f7f8;color:#172e3e;margin:0}main{max-width:1060px;margin:auto;padding:32px 22px 56px}header,section{background:white;border:1px solid #dbe4e9;padding:clamp(14px,3vw,30px);border-radius:12px;margin:16px 0}header{background:#122f40;color:#f8fbff}h1{font-size:clamp(25px,4.5vw,41px);line-height:1.1;margin:14px 0}h2{font-size:22px;margin:0 0 10px}b{color:#86ddcc;letter-spacing:.11em;font-size:13px}p{max-width:88ch;margin:10px 0}a,summary{color:#12615d}summary{cursor:pointer;font-weight:600;padding:10px 0}table{border-collapse:collapse;width:100%;font-weight:500;font-size:14px;font-variant-numeric:tabular-nums;white-space:nowrap}th,td{text-align:right;padding:9px;border-bottom:1px solid #e2eaed}th:first-child,td:first-child{text-align:left}th{color:#365262;background:#f0f5f7}tr.ref{background:#d5eee8}tr:hover{background:#edf7fc}.scroll{overflow:auto}small{color:#465c6a}svg{width:100%;min-width:650px}text{font-size:14px;fill:#294759}details{border-top:1px solid #e2eaed}footer{font-size:14px} @media print{body{background:white}section{break-inside:avoid}}
</style><main><header><b>CONSDRED-SMPC &nbsp; / &nbsp; TABLE III</b>""",
        f"<h1>{title}</h1><p>Numerical agreement remains unconfirmed. The published result is 189 successes in 220 attempts. None of the twelve settings below reproduces all three success counts and position RMSEs.</p>",
        f"<p>{runs:,} paired and repeated simulations · {failures:,} failures · {collapses} simulated collapses · {disagreements} event mismatches between solvers</p></header>",
    ]
    entries = {}
    for s, rows in data.items():
        for r in rows:
            entries.setdefault((s, r["profile"], r["controller"]), []).append(r)
    ref = [r for r in read("table_iii.csv") if r["controller"] == "ConsDRED-SMPC"]

    def reference(i, k):
        return next(r["paper"] for r in ref if r["case"] == str(i) and r["metric"] == k)

    parts.append(
        """<section><h2>Frozen policy across twelve settings</h2><p>Each cell shows successful flights / attempts and mean successful-flight position RMSE in metres. External forces are in m/s². The archived validation selected SGD seed 11 before these tests.</p><div class="scroll"><table><tr><th>Wind exposure · observer</th>"""
    )
    parts.extend(f"<th>{v}</th>" for v in FORCES)
    parts.append('</tr><tr class="ref"><td>Published · Table III</td>')
    for i, n in enumerate((60, 80, 80), 1):
        parts.append(
            f"<td>{int(float(reference(i, 'successes')))}/{n} · {float(reference(i, 'rmse_mean')):.2f}</td>"
        )
    parts.append("</tr>")
    for observer in ("original", *LABELS):
        for exposure in ("spatial", "time", "arc"):
            s = "holdout" if exposure == "spatial" and observer != "original" else "timing"
            p = (
                exposure
                if observer == "original"
                else observer
                if s == "holdout"
                else exposure + "_" + observer
            )
            label = LABELS.get(observer, "Original proxy")
            parts.append(f"<tr><td>{exposure.title()} · {label}</td>")
            for r in entries[s, p, "seed11"]:
                parts.append(
                    f"<td>{r['successes']}/{r['trials']} · {float(r['rmse_mean']):.4f}</td>"
                )
            parts.append("</tr>")
    parts.append(
        """</table></div><p><small>Compare timing within each observer. The original proxy uses the archived plant seeds. The other three observers share new plant draws. Bias can delay arrival until timeout. Success-only averages then omit the more difficult attempts.</small></p></section>"""
    )
    parts.append(
        '<section><h2>First force · position error (m)</h2><div class="scroll">'
        + plot()
        + "</div>"
    )
    parts.append(
        f"""<p>The digitized single flight in Fig. 6 has a trace RMS of {panel["6"]["rms_of_trace_m"]:.4f} m. The curve in Fig. 5 summarizes multiple flights. Neither trace determines the distribution across successful flights. Simulated lines are means for successful flights under spatial exposure, with elapsed time normalized separately for each flight.</p></section>"""
    )
    parts.append(
        "<section><h2>Inspect all policies and baselines</h2><p>Expand a group for Wilson 95% intervals, RMSE and operation time. A dash denotes an empty success set. The intervals condition on the policy and simulator.</p>"
    )
    for s in studies:
        for p in dict.fromkeys(r["profile"] for r in data[s]):
            parts.append(
                f'<details><summary>{s.title()} · {p.replace("_", " ")}</summary><div class="scroll"><table><tr><th>Controller</th><th>Force</th><th>Successes</th><th>95% interval</th><th>All RMSE (m)</th><th>Success RMSE (m)</th><th>Success time (s)</th></tr>'
            )
            for r in data[s]:
                if r["profile"] != p:
                    continue
                vals = [
                    f"{float(r[k]):.4f}" if r[k] else "—"
                    for k in ("rmse_all", "rmse_mean", "time_s_mean")
                ]
                parts.append(
                    f"<tr><td>{r['controller']}</td><td>{r['case']}</td><td>{r['successes']}/{r['trials']}</td><td>{float(r['wilson_low']):.1%} – {float(r['wilson_high']):.1%}</td>"
                    + "".join(f"<td>{v}</td>" for v in vals)
                    + "</tr>"
                )
            parts.append("</table></div></details>")
    parts.append(
        """</section><footer>These are synthetic sensitivity studies. The figures are digitized from <a href="https://doi.org/10.1109/TASE.2024.3432405">Wang and Boyle</a>. The noise scales come from a separate <a href="https://arxiv.org/pdf/2011.03993#page=5">VID-Fusion roped-flight experiment</a>. The original RotorS scene, planner outputs, sensor records and checkpoints remain unavailable. See <a href="../docs/evidence.md">methods and limitations</a>.</footer></main></html>"""
    )
    return "\n".join(parts) + "\n"


if __name__ == "__main__":
    (ROOT / "evidence.html").write_text(build(), encoding="utf-8")
