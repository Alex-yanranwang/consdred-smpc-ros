"""Table III references for post-processing only. Never imported by training or rollout code."""

import csv

# Wang and Boyle, DOI 10.1109/TASE.2024.3432405. Rows in printed order.
# Success count, then mean and variance of time, accumulated error, RMSE and constraint return.
# Missing statistics are dashes in the paper. The third force is E_f,3 in the table body.
METHODS = (
    "PD",
    "PD + VID-Fusion",
    "ADP",
    "SMPC",
    "SMPC + VID-Fusion",
    "GP-SMPC",
    "CRPO + SMPC",
    "QuaDRED-SMPC",
    "ConsDRED-SMPC",
)
PUBLISHED = (
    (
        60,
        (
            (7, 37.61, 3.83, 31.53, 5.13, 1.31, 0.147, 252, 31.3),
            (25, 29.16, 3.48, 25.51, 4.20, 0.94, 0.123, 239, 25.4),
            (21, 33.87, 5.78, 29.43, 6.17, 0.95, 0.175, 246, 41.9),
            (29, 32.16, 2.15, 25.48, 4.85, 0.86, 0.140, 251, 24.4),
            (47, 17.31, 1.43, 12.59, 2.81, 0.48, 0.082, 247, 27.4),
            (41, 26.85, 1.05, 21.62, 4.16, 0.62, 0.133, 231, 19.3),
            (41, 31.26, 3.14, 19.58, 3.78, 0.58, 0.115, 36, 8.8),
            (55, 10.58, 1.85, 7.53, 1.62, 0.21, 0.042, 141, 12.5),
            (53, 10.89, 1.12, 5.52, 1.55, 0.16, 0.052, 18, 9.1),
        ),
    ),
    (
        80,
        (
            (2,),
            (10, 38.09, 3.71, 29.28, 4.77, 1.17, 0.146, 255, 35.8),
            (15, 41.16, 5.94, 32.56, 7.21, 1.51, 0.214, 259, 40.5),
            (9, 40.67, 3.83, 31.74, 4.88, 1.33, 0.145, 242, 28.4),
            (56, 23.84, 3.49, 13.83, 3.11, 0.50, 0.094, 246, 23.5),
            (15, 36.15, 3.17, 24.11, 4.02, 0.87, 0.135, 273, 20.7),
            (50, 28.33, 4.37, 19.84, 3.77, 0.67, 0.117, 31, 10.1),
            (66, 12.20, 3.35, 9.35, 1.70, 0.23, 0.041, 176, 13.5),
            (67, 14.11, 2.96, 9.89, 1.81, 0.26, 0.050, 33, 11.2),
        ),
    ),
    (
        80,
        (
            (0,),
            (2,),
            (8, 42.26, 6.26, 39.64, 7.73, 1.77, 0.210, 257, 42.7),
            (2,),
            (48, 30.62, 4.47, 24.07, 4.08, 0.84, 0.125, 250, 27.1),
            (0,),
            (41, 28.56, 5.63, 29.11, 4.19, 0.97, 0.116, 35, 14.5),
            (67, 13.62, 3.28, 12.36, 1.72, 0.34, 0.052, 189, 16.2),
            (69, 11.87, 3.45, 11.98, 1.83, 0.31, 0.058, 40, 11.8),
        ),
    ),
)
MATCHES = {"PD": "pd", "SMPC": "smpc", "ConsDRED-SMPC": "consdred"}
METRICS = {
    "time_s": "Operation time (s)",
    "sum_error": "Accumulated error (m, proxy)",
    "rmse": "Position RMSE (m)",
    "discounted_constraint": "Constraint return (proxy)",
}


def compare(rows, path):
    """Write a long-form comparison. Leave unmatched and undefined measurements blank."""
    results = []
    by_key = {(int(r["case"]), r["method"]): r for r in rows}
    for case, (count, block) in enumerate(PUBLISHED, 1):
        for name, values in zip(METHODS, block):
            row = by_key.get((case, MATCHES.get(name)))
            simulated_count = int(row["trials"]) if row else None

            def append(metric, paper, simulated, comparable=True):
                value = float(simulated) if simulated not in (None, "") else None
                diff = (
                    value - paper
                    if comparable and value is not None and paper is not None
                    else None
                )
                results.append(
                    dict(
                        case=case,
                        controller=name,
                        simulation=row["method"] if row else None,
                        paper_trials=count,
                        simulated_trials=simulated_count,
                        metric=metric,
                        paper=paper,
                        simulated=value,
                        delta=diff,
                    )
                )

            append(
                "successes",
                values[0],
                row["successes"] if row else None,
                simulated_count == count,
            )
            append(
                "success_rate",
                values[0] / count,
                int(row["successes"]) / simulated_count if row else None,
            )
            for j, key in enumerate(METRICS):
                for k, suffix in enumerate(("_success", "_var_success")):
                    label = key + ("_var" if k else "_mean")
                    append(
                        label,
                        values[1 + 2 * j + k] if len(values) > 1 else None,
                        row[key + suffix] if row else None,
                    )
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    return results
