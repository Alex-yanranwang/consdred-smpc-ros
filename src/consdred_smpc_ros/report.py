"""Read-only comparison with Table III. No training or control imports."""

import argparse
import csv
import json
from pathlib import Path

# Published successes, trial count, RMSE, constraint return. For display only.
PAPER = [(53, 60, 0.16, 18), (67, 80, 0.26, 33), (69, 80, 0.31, 40)]
LABEL = {"consdred": "ConsDRED-SMPC", "observer": "仅风估计", "smpc": "无补偿 SMPC", "pd": "PD"}
COLOR = {"consdred": "#007d6a", "observer": "#d97706", "smpc": "#52637f", "pd": "#9e65b0"}


def read(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def chart(data, duration, unit, xlabel):
    peak = max(max(series) for series in data.values())
    top = max(0.1, int(peak * 10 + 1) / 10)
    svg = ['<svg viewBox="0 0 960 235" role="img">']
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
    legend = "　".join(f'<b style="color:{COLOR[k]}">━━ {LABEL[k]}</b>' for k in data)
    return f'<div class="legend">{unit}　/　{xlabel}　　 {legend}</div>' + "".join(svg)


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
        table.append(f"""<tr><th>F{case}</th><td>{won}/{count}</td><td>{int(m["successes"])}/{int(m["trials"])}</td>
          <td>{published:.2f}</td><td><strong>{actual}</strong></td><td>{error}</td>
          <td>{cost}</td><td>{float(m["constraint_all"]):.2f}</td></tr>""")
        series = {
            k: [float(r["error_m"]) for r in read(folder / f"F{case}_{k}.csv")] for k in LABEL
        }
        stats = " · ".join(f"{LABEL[k]} {float(case_rows[k]['rmse_all']):.4f}" for k in LABEL)
        charts.append(
            f"<section><h2>F{case}　首条轨迹的位置误差</h2>"
            + chart(series, 12.5, "误差 (m)", "时间 (s)")
            + f"<p>全部轨迹平均 RMSE (m)　{stats}</p></section>"
        )
    training = ""
    if (folder / "training.csv").is_file():
        records = read(folder / "training.csv")
        val = [float(r["val_rmse"]) for r in records]
        updates = sum(int(r["cost_updates"]) for r in records)
        training = (
            "<section><h2>验证集跟踪误差</h2>"
            + chart({"consdred": val}, int(records[-1]["episodes"]), "RMSE (m)", "训练回合")
            + f"<p>训练共 {int(records[-1]['updates']):,} 次更新，其中 {updates:,} 次按约束目标更新。验证集决定权重选择，测试集单独评估。</p></section>"
        )
    html = f"""<!doctype html><html lang="zh"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>ConsDRED-SMPC 仿真复核</title>
    <style>
    body{{max-width:1000px;margin:auto;background:#f1f5f5;font:16px/1.65 system-ui,sans-serif;color:#172f40;padding:36px 16px}}
    section{{background:white;padding:18px 24px;margin:18px 0;border-radius:10px;break-inside:avoid}}
    h1,h2{{line-height:1.35;margin:6px 0 16px}} h2{{font-size:20px}}
    p,.legend{{font-size:14px;color:#536674}}strong,small{{color:#007d6a;font-weight:700}}
    table{{width:100%;text-align:right;border-collapse:collapse;font-size:15px;font-variant-numeric:tabular-nums}}
    th,td{{padding:10px 7px;border-bottom:1px solid #dce4e6;white-space:nowrap}}
    th:first-child{{text-align:left}} text{{font-size:13px;fill:#546675}}
    svg{{width:100%;display:block}}a{{color:#007d6a}}
    </style>
    <small>ConsDRED-SMPC　/　独立闭环仿真</small>
    <h1>三组风扰下的跟踪表现</h1>
    <p>使用第 {int(run["episode"])} 回合的权重。重建了七航点场景、风观测器和成功判据。结果用于检查趋势，不能替代原始 RotorS 或实飞实验。</p>
    <section><h2>与论文表 III 的差异</h2>
    <div style="overflow-x:auto"><table><thead><tr><th>风扰</th><th>论文成功</th><th>本次成功</th><th>论文 RMSE</th>
    <th>本次 RMSE</th><th>差值 (m)</th><th>论文约束</th><th>本次约束</th></tr></thead>
    <tbody>{"".join(table)}</tbody></table></div>
    <p>RMSE 仅对成功轨迹求平均，差值为本次减论文。约束列列出论文报告值及本次全部轨迹的平均违规计数，区域几何和任务时长存在差异。空值表示没有成功轨迹。</p></section>
    {training}{"".join(charts)}
    <p>F1、F2、F3 的水平外部加速度分别为 (0, 3)、(−3, 3)、(−4, 4) m/s²。每条误差曲线按 80 Hz 绘制，统计量按 16 Hz 计算。</p>
    <a href="https://doi.org/10.1109/TASE.2024.3432405">Wang &amp; Boyle · IEEE T-ASE · Table III</a>
    </html>"""
    (folder / "report.html").write_text(html, encoding="utf-8")
    print(folder / "report.html")
    return delta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=Path("runs/eval"))
    report(**vars(parser.parse_args()))
