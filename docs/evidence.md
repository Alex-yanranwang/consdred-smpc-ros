# Table III evidence and sensitivity analysis

[Offline report](../results/evidence.html) · [Figure data](../results/figures/) · [Observer experiment](../results/holdout/) · [Disturbance timing experiment](../results/timing/) · [File checksums](../results/evidence.sha256)

**Numerical agreement remains unconfirmed.** Table III reports 189 successes in 220 attempts for ConsDRED-SMPC. The same actor was evaluated under twelve combinations of disturbance timing and force estimation. No combination reproduced all three success counts and mean position RMSEs. The two studies contain 6,820 synthetic records, including matched comparisons and 220 repeats of the archived reference experiment. All 1,487 failures reached the 45 s timeout. No simulated flight triggered the collapse detector. This limits what these results can establish about collision avoidance.

## What the measurements support

| Evidence | Acquisition | Use and limitations |
|---|---|---|
| [Wang and Boyle, Table III](https://doi.org/10.1109/TASE.2024.3432405) | [Published aggregates](../src/consdred_smpc_ros/table_iii.py) for 27 controller and force combinations | Comparisons only. Dashes remain missing. No individual experimental flights were inferred from these moments. |
| [Wang and Boyle, Figs. 5 and 6](https://doi.org/10.1109/TASE.2024.3432405) | [Digitized ConsDRED curves](../results/figures/curves.csv) and [disturbance intervals](../results/figures/disturbance.json) from the early access PDF | Only the shaded intervals enter timing experiments. The orange tracking traces are for visual comparison. Neither supplies the original trajectory logs. |
| [Ding et al., VID-Fusion, Fig. 4](https://arxiv.org/pdf/2011.03993#page=5) | External force estimation RMSE of 0.488, 0.751 and 0.442 m/s² on the three axes in a roped flight with a force sensor | Independent scales for synthetic observation errors. The platform, load and task differ from Table III. The [public VID-Fusion experiments](https://github.com/ZJU-FAST-Lab/VID-Fusion#3-run-in-vid-dataset) do not supply these specific RotorS flights. |
| [Reconstructed simulator](reproduction.md) | Nonlinear rigid body, rotor lag, SADF-SMPC, 80 Hz integration, 20 Hz control and 16 Hz measurements | The world, seven-waypoint spline, observer, gains, tolerances and collapse model contain assumptions. The original RotorS plugin, Kino-JSS outputs, VID-Fusion records, training transfer and model weights remain unavailable. |

The policy was fixed by [the earlier validation run](../results/validation.csv) at SGD seed 11. The additional tests use the six archived actors without retraining. The simulator reads no Table III performance targets. The cases, published results and earlier evaluation were known when this study was designed. New random draws test sensitivity within the reconstruction. They cannot substitute for an independent replication on the original platform.

## Results for the frozen policy

Each cell gives successes / attempts and mean position RMSE across successful flights in metres. Rows with few successes condition on a smaller, potentially easier subset. Compare them alongside the all-attempt metrics. The two CSV files list the differences for every reported metric, including variances.

| Wind exposure | Observer | [0, 3, 0] | [−3, 3, 0] | [−4, 4, 0] |
|---|---|---:|---:|---:|
| Table III | Published | 53/60 · 0.16 | 67/80 · 0.26 | 69/80 · 0.31 |
| Spatial | Original proxy | 60/60 · 0.1302 | 80/80 · 0.1656 | 80/80 · 0.1974 |
| Time | Original proxy | 60/60 · 0.1400 | 80/80 · 0.1810 | 80/80 · 0.2167 |
| Arc length | Original proxy | 60/60 · 0.1382 | 80/80 · 0.1845 | 80/80 · 0.2221 |
| Spatial | Independent | 60/60 · 0.1342 | 80/80 · 0.1669 | 80/80 · 0.2155 |
| Time | Independent | 60/60 · 0.1315 | 80/80 · 0.1676 | 80/80 · 0.2383 |
| Arc length | Independent | 60/60 · 0.1414 | 80/80 · 0.1794 | 80/80 · 0.2423 |
| Spatial | Correlated | 60/60 · 0.1588 | 80/80 · 0.1884 | 80/80 · 0.2336 |
| Time | Correlated | 60/60 · 0.1577 | 80/80 · 0.1907 | 80/80 · 0.2535 |
| Arc length | Correlated | 60/60 · 0.1646 | 80/80 · 0.2004 | 80/80 · 0.2597 |
| Spatial | Constant bias | 20/60 · 0.1395 | 27/80 · 0.1509 | 31/80 · 0.1932 |
| Time | Constant bias | 28/60 · 0.1705 | 32/80 · 0.1626 | 34/80 · 0.2057 |
| Arc length | Constant bias | 21/60 · 0.1444 | 25/80 · 0.1523 | 31/80 · 0.2089 |

[Spatial observer differences](../results/holdout/differences.csv) · [Timing differences](../results/timing/differences.csv) · [All actors and baselines](../results/holdout/summary.csv)

In the spatial experiment with correlated noise, the selected actor's RMSE exceeded that of SMPC with the same observer and zero residuals by 0.0324, 0.0377 and 0.0423 m. All of these pairs completed. The [paired results](../results/holdout/paired.csv) include the other noise profiles and the SMPC baseline without an observer. There is no new GP-SMPC or full VID-Fusion implementation in this experiment.

### Observer and disturbance timing

- The [observer study](../src/consdred_smpc_ros/holdout.py) uses 60, 80 and 80 attempts for each of six actors and an observer-only baseline under each of three noise profiles. SMPC without an observer input runs once per case. This yields 4,840 records. The observer estimates interval acceleration from the velocity change minus the integrated propulsion contribution. The policy only receives the estimate on the following step. The actual applied external force is logged for diagnostics and remains hidden from the policy.
- Each synthetic observer adds a stationary Gaussian error with independent axes. The first draw has the Fig. 4 axis scales. Subsequent errors follow `e[t] = rho * e[t-1] + sqrt(1 - rho²) * z[t]` with fresh draws of the same scales. Values of 0, 0.65 and 1 for rho represent independent noise, the memory coefficient of the previous low-pass filter, and a per-flight bias. These are assumptions. The roped flight does not identify the temporal correlation, distribution or bias in Table III. Realized residuals include observer integration error. Fixed bias and early stopping can change sample-weighted RMS values.
- The [timing study](../src/consdred_smpc_ros/timing.py) contains 1,980 records. It first repeats the archived spatial setting and changes only the external force schedule to two alternatives. It then crosses those two alternatives with all three synthetic observers. Each shaded interval endpoint is averaged across the two figures and divided by 1,100. The resulting fractions are applied either to elapsed reference time or to cumulative 3-D reference arc length. The fixed schedules ignore deviations from the reference. They leave the unsafe zone unchanged. Applying the first force's schedule to the other two cases is an extrapolation.
- The original observer uses the archived seed 3100000 plus the case number. Synthetic observers use separate plant and sensor streams with seeds 4100000 and 5100000 plus the case number. Within these comparisons, the same trial index uses matched randomness across controllers and timing schedules. The original observer draws from the plant stream, so comparing it against a synthetic observer also changes plant draws. No independent-flight interpretation is justified for the pooled record count.
- [Training checks](../results/holdout/training_checks.csv) retain all six 1,000-episode histories. All six logged zero constraint-minimizing updates. The largest observed per-episode count in either cost channel was 29, below the assumed relaxed limit of 55. The switch uses critic estimates. Episode averages alone cannot diagnose every update. The SGD reward critic at seed 23 ended above eight million even though rewards are nonpositive. The selected seed 11 also ended with a positive estimate. Closed-loop results cannot establish critic convergence or validate the constraint branch.

### Reading the paper

The [Table III arithmetic](../results/holdout/paper_reductions.csv) uses 100 × (1 − ConsDRED-SMPC / GP-SMPC) separately for each printed mean. The last two columns bound the effects of rounding each input to its printed precision. These bounds are distinct from sampling confidence intervals.

| Force | Operation time | Accumulated error | RMSE | Accumulative constrained return |
|---|---:|---:|---:|---:|
| First | 59.44% | 74.47% | 74.19% | 92.21% |
| Second | 60.97% | 58.98% | 70.11% | 87.91% |
| Third | — | — | — | — |

GP-SMPC has zero successes in the third case. The first two RMSE comparisons exceed 70% at the printed means. Rounding alone permits the second comparison to fall slightly below 70%. Neither time comparison exceeds 61% even allowing for rounding. The paper's broader claims require a specified baseline, aggregation and evaluation population before they can be interpreted as per-case guarantees.

**Accumulation check.** Suppose each successful flight used exactly k nonnegative distance errors for both a sum S and an RMS R. Then S² ≥ k R² for each flight, hence k ≤ mean(S²) / mean(R²). Use the reported means and variances to recover these second moments. To allow for rounding and either variance divisor, use the upper rounded mean squared plus the upper variance for S, and the lower rounded mean squared plus (n−1)/n times the lower variance for R. The [bounds](../results/holdout/common_grid_bound.csv) exclude 1,100 shared samples in all three cases under these assumptions. The paper may use different grids, weights, samples or aggregation rules. The 16 Hz distance sum and discounted constraint sum remain proxies.

**Digitization.** At each image column the script takes the median row of the orange trace, removes the legend, and interpolates to 1,100 plotted indices using six horizontal ticks. The [calibration](../results/figures/calibration.json) records JPEG stream hashes, geometry, mask sensitivity and a two-pixel vertical shift check. The Fig. 6 trace RMS is about 0.1684 m, with a shift sensitivity of about 0.1654–0.1714 m. This is one plotted flight. Fig. 5 gives a summary curve whose RMS is about 0.1423 m. Neither statistic is the average per-flight RMSE from footnote 10. The plotted index has an ambiguous physical time scale. Simulation overlays use normalized elapsed time.

## Reproduce and audit

Run from the repository root with the [normal dependencies](../README.md#quick-start). A matching ACADOS build is optional for the portable replay. These commands preserve the archive.

```bash
shasum -a 256 -c results/evidence.sha256
./run.sh test
./run.sh holdout
./run.sh timing
./run.sh audit runs/holdout --against results/holdout
./run.sh audit runs/timing --against results/timing
```

Use a portable replay for the two cross-checks above. When both runs use the same backend, omit `--against`. For a new native run follow the [ACADOS guide](acados.md). To rebuild the offline page from the archive, run `python scripts/evidence_report.py`.

To repeat figure extraction, use the IEEE early access version, PDF page 13, with Poppler, NumPy and Pillow. The script checks the two JPEG hashes before applying the pixel calibration. A different edition may have different streams or pagination.

```bash
mkdir -p runs/figures
pdfimages -f 13 -l 13 -j "$PAPER_PDF" runs/figures/plot
python scripts/digitize_tracking.py runs/figures/plot-000.jpg runs/figures/plot-001.jpg runs/figures
```

### File format and verification

- Each `protocol.json` records seeds, solver and input hashes. A row of `trials.csv` is identified by case, profile, controller and one-based trial number. In `F{case}_{profile}_{controller}.npz`, use `offsets[j]:offsets[j+1]` for zero-based flight j. The four motion columns are world position in metres and speed in m/s. Residual columns contain estimated minus interval-average external acceleration in m/s². Motion uses float64 and diagnostic residuals use float32. Samples start at 1/16 s. Zero in `strike_tick` means no collapse. A positive value is the first collapse tick on the 80 Hz clock.
- The [audit](../src/consdred_smpc_ros/audit.py) recomputes first arrival, duration, position error, envelope and unsafe zone counts, and discounted returns using stored motion and collapse events. The records do not contain every 80 Hz attitude, so the first strike itself requires simulation replay. The audit validates checkpoint hashes and group coverage and checks that the spatial control repeats the earlier evaluation.
- In `summary.csv`, suffixes `_mean` and `_var` use successful flights and population variance. Suffix `_all` includes failures. Wilson 95% success intervals condition on each policy, model and case. In `paired.csv`, delta is actor or alternative schedule minus baseline on jointly successful pairs. Intervals are 95% percentile bootstrap estimates with 10,000 paired resamples. Discordant outcomes are listed separately. No multiple-testing adjustment is applied.
- ACADOS and the portable solver agreed on successes, collapse ticks, durations and both violation counts across all archived attempts. The maximum per-flight RMSE difference was below 3 × 10⁻⁸ m. The [observer checks](../results/holdout/backend.csv) and [timing checks](../results/timing/backend.csv) describe solver agreement within the same dynamics and policy.
