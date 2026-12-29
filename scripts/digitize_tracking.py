"""Extract the orange position-error traces from the IEEE early access PDF.

Input files are the page 13 JPEG streams produced by pdfimages -j. No figures
or pages are distributed. Extracted tracking errors are for comparison only. The disturbance bands
are used in a separate timing experiment.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

# Calibration in unscaled image pixels. x marks every 200 plot samples.
# The final panel in each figure shows tracking position error.
PANELS = {
    5: dict(
        sha256="71475ba8817c6bfc2865d1753be288fa0afd0fa77b8c911f1e7a4ae5ada7f04c",
        size=[4127, 2394],
        x_ticks=[279, 961.5, 1644, 2328, 3011, 3695],
        force_panel=[165, 455],
        y_zero=2179,
        y_top=1888,
        full_scale_m=1.6,
        legend_bottom=2095,
        role="summary curve",
    ),
    6: dict(
        sha256="99a65231e37146fdc670f59133818671dd611a3a149b741a0a2740b76f8b92d1",
        size=[4003, 2360],
        x_ticks=[309, 963, 1618.5, 2274.5, 2929.5, 3585.5],
        force_panel=[202, 718],
        y_zero=2153,
        y_top=1637,
        full_scale_m=1.0,
        legend_bottom=2014,
        role="one flight",
    ),
}


def extract(path, panel):
    if hashlib.sha256(path.read_bytes()).hexdigest() != panel["sha256"]:
        raise ValueError(f"Unexpected JPEG stream for {path}, check the version and page")
    with Image.open(path) as source:
        if list(source.size) != panel["size"]:
            raise ValueError("Calibration does not apply to this image size")
        rgb = np.asarray(source.convert("RGB"))
    # Exclude the legend rectangle. Detect by color over the entire remaining panel.
    top, bottom = panel["y_top"], panel["y_zero"]
    left = int(panel["x_ticks"][0])
    red, green, blue = rgb[top : bottom + 1].astype(np.int16).transpose(2, 0, 1)
    index = np.arange(1, 1101)
    step, intercept = np.polyfit(np.arange(6) * 200, panel["x_ticks"], 1)
    columns = intercept + index * step
    scale = panel["full_scale_m"] / (bottom - top)

    def trace(contrast):
        mask = (red > 170) & (red - green > contrast) & (green - blue > 12) & (green < 180)
        mask[: panel["legend_bottom"] + 1 - top, : left + 520] = False
        mask[:, :left] = False
        mask[:, int(np.ceil(columns[-1])) + 3 :] = False
        valid = np.flatnonzero(mask.any(0))
        if len(valid) < 0.9 * (columns[-1] - left) or np.diff(valid).max() > 18:
            raise ValueError("Insufficient orange trace coverage")
        center = np.array([np.median(np.flatnonzero(mask[:, x])) for x in valid]) + top
        near = np.interp(columns, valid, center)
        missing = ~mask[:, np.rint(columns).astype(int)].any(0)
        return (bottom - near) * scale, missing

    estimates, missing = trace(65)
    alt, _ = trace(50)

    def rms(x):
        return float(np.sqrt(np.mean(x * x)))

    # Detect the two shaded intervals in the force panel independently of the error trace.
    y0, y1 = panel["force_panel"]
    r, g, b = rgb[y0:y1].astype(np.int16).transpose(2, 0, 1)
    warm = (r > 225) & (g > 189) & (r - b > 11) & (r - g > 4)
    cols = np.flatnonzero(warm.mean(0) > 0.6)
    spans = [
        [int(a[0]), int(a[-1])]
        for a in np.split(cols, np.flatnonzero(np.diff(cols) > 2) + 1)
        if len(a) > 5
    ]
    if len(spans) != 2:
        raise ValueError("Expected two external disturbance intervals")
    stats = dict(
        panel,
        disturbance_columns=spans,
        x_intercept_px=intercept,
        x_step_px=step,
        grid_points=len(index),
        missing_nearest_column=int(missing.sum()),
        meters_per_pixel=scale,
        rms_of_trace_m=rms(estimates),
        lower_two_px_m=rms(np.maximum(estimates - 2 * scale, 0)),
        upper_two_px_m=rms(estimates + 2 * scale),
        alternative_mask_rms_m=rms(alt),
    )
    return zip(index, columns, estimates, alt, missing.astype(int)), stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fig5", type=Path)
    parser.add_argument("fig6", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    stats = {}
    with (args.out / "curves.csv").open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(
            [
                "figure",
                "plot_index",
                "pixel_x",
                "error_m",
                "alternative_error_m",
                "missing_nearest_column",
            ]
        )
        for num, path in ((5, args.fig5), (6, args.fig6)):
            rows, stats[num] = extract(path, PANELS[num])
            writer.writerows((num, *r) for r in rows)
            print(num, stats[num]["rms_of_trace_m"], stats[num]["missing_nearest_column"])
    intervals = [
        ((np.asarray(v["disturbance_columns"]) - v["x_intercept_px"]) / v["x_step_px"]).tolist()
        for v in stats.values()
    ]
    (args.out / "disturbance.json").write_text(
        json.dumps(dict(grid=1100, figure5=intervals[0], figure6=intervals[1]), indent=2) + "\n"
    )
    (args.out / "calibration.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    main()
