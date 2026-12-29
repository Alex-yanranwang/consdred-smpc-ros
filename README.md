# ConsDRED-SMPC for Quadrotor UAV Tracking Control

[Paper](https://doi.org/10.1109/TASE.2024.3432405) · [arXiv](https://arxiv.org/abs/2302.11694) · [Project page](https://alex-yanranwang.github.io/ConsDRED-SMPC.html) · [Project repository](https://github.com/Alex-yanranwang/ConsDRED-SMPC) · [Video](https://youtu.be/Yciyalys6XY)

This repository implements the trajectory tracking framework described in **Constrained Reinforcement Learning Using Distributional Representation for Trustworthy Quadrotor UAV Tracking Control** by Yanran Wang and David Boyle.

The **Constrained Distributional REinforced-Disturbance-estimator (ConsDRED)** uses the quadrotor state and wind estimate to predict residual aerodynamic disturbances over 20 control intervals. The **Stochastic Model Predictive Controller (SMPC)** uses **Simplified Affine Disturbance Feedback (SADF)** to track a reference trajectory under external forces.

The standalone simulation reconstructs the Table III experiment. The archived runs use ACADOS for the condensed control problem. The public materials do not include the original RotorS world, Kino-JSS trajectories, VID-Fusion records or trained policies. A separate ROS 1 package integrates the tracker with [A-Framework-for-Robot-Autonomy](https://github.com/Alex-yanranwang/A-Framework-for-Robot-Autonomy).

## Quick start

Run the following commands from the repository root with Python 3.11 or 3.12. The standalone experiments do not require ROS.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt pytest
./run.sh test
./run.sh eval
./run.sh report
```

The quick start uses the portable solver. To run the same ACADOS backend as the archived experiment, follow the [build and reproduction instructions](docs/acados.md). Both paths use the same dynamics, disturbance horizon and objective.

Open `runs/eval/report.html` in a browser. The report works offline. The evaluation loads [the trained actor](models/actor.pt) and runs four controllers under three external force conditions for a total of 880 trajectories. For a quick check, run `./run.sh eval --trials 2` before generating the report.

| Command | Purpose | Output |
|---|---|---|
| `./run.sh reproduce` | Train three final actors for 1,000 episodes each, validate, evaluate and report | `runs/reproduction/` |
| `./run.sh train` | Train a single ConsDRED actor and save the final checkpoint | `runs/train/` |
| `./run.sh eval` | Evaluate the supplied actor and three baselines on paired trials | `runs/eval/` |
| `./run.sh sensitivity` | Repeat the paired trials at three arrival radii | `runs/sensitivity/sensitivity.csv` |
| `./run.sh stress` | Test active constraints and infeasibility in SADF-SMPC | `runs/stress/active.csv` |

Use `./run.sh reproduce runs/another` to choose a different output directory or `PYTHON=/path/to/python ./run.sh test` to select an interpreter. The launcher also recognizes a local `.venv` or a sibling `.venv-consdred312` environment. Default commands preserve the [archived results](results/). See the [tested environment](results/environment.txt) and [ROS 1 integration guide](docs/ros.md).

## Simulated trajectory tracking under programmatic external forces

The [protocol audit](docs/reproduction.md) distinguishes settings from the paper and reconstructed inputs. The 200-step horizon applies to training episodes. Evaluation stops at arrival, collapse or timeout. Footnote 10 averages the RMSE of each successful trajectory. The archived results use the final actor selected by [independent validation](results/validation.csv) before evaluating the forces listed below. All force values are in m/s².

The three result columns show **successful flights / attempts · mean successful-flight RMSE (m)**. The difference compares the revised simulation with Table III. The [earlier simulation](https://github.com/Alex-yanranwang/consdred-smpc-ros/tree/051fbd5/results) used a fixed 12.5 s test window and a peak-error cutoff, so its success criterion differs from the revised one.

| External force | Paper | Earlier simulation | Revised simulation | RMSE difference (m) |
|---|---:|---:|---:|---:|
| [0, 3, 0] | 53/60 · 0.16 | 60/60 · 0.1215 | 60/60 · 0.1302 | -0.0298 |
| [−3, 3, 0] | 67/80 · 0.26 | 80/80 · 0.1744 | 80/80 · 0.1656 | -0.0944 |
| [−4, 4, 0] | 69/80 · 0.31 | 80/80 · 0.2229 | 80/80 · 0.1974 | -0.1126 |

The validation rule selected seed 11 after 1,000 episodes and 199,873 updates. The selected policy completed 48 of 48 validation flights. Only the first RMSE moved closer to the paper. All 220 test flights succeeded with this seed, compared with 189 in Table III. The other two SGD policies completed 0 and 106 test flights. None of the six runs triggered a constraint-minimizing policy update. [Results by training seed and arrival radius](docs/reproduction.md#sensitivity-to-training-and-arrival-criteria) show the range of outcomes.

[Table III differences](results/table_iii.csv) · [Offline report](results/report.html) · [Training](results/training.csv) · [Individual trials](results/trials.csv) · [Summary statistics](results/summary.csv) · [Sensitivity](results/sensitivity.csv)

The comparison file includes the reported means and variances for all available rows. Missing simulations and undefined statistics are blank. The accumulated error and constrained return columns are proxies because the original accumulation rules are unavailable. The additional SMPC + wind estimate baseline uses a velocity and thrust observer. The results do not establish gains over GP-SMPC, constraint convergence or real-world performance.

## Additional Table III evidence

The [evidence report](results/evidence.html) and [methods](docs/evidence.md) cover 6,820 synthetic flight records, including repeated controls and paired comparisons. They separate digitized curves from the IEEE paper, independent error scales from the VID-Fusion roped flight, and new simulations. None of twelve settings for the validation-selected actor reproduced all three success counts and position RMSEs. All simulated failures were timeouts.

[Observer experiments](results/holdout/summary.csv) · [Timing experiments](results/timing/summary.csv) · [Training diagnostics](results/holdout/training_checks.csv) · [Table III arithmetic](results/holdout/paper_reductions.csv) · [Checksums](results/evidence.sha256)

## Independent runs

Run a single training seed and evaluate its final checkpoint with the same three external forces.

```bash
./run.sh train --seed 11 --out runs/seed11
./run.sh eval --checkpoint runs/seed11/actor.pt --out runs/seed11
./run.sh report runs/seed11
```

[Archived variants](results/variants/) contain model weights, training histories and trial statistics. The [ACADOS guide](docs/acados.md) also describes the Adam optimizer ablation.

## Citation

Yanran Wang and David Boyle, “Constrained Reinforcement Learning Using Distributional Representation for Trustworthy Quadrotor UAV Tracking Control,” *IEEE Transactions on Automation Science and Engineering*, vol. 22, pp. 5877–5894, 2025. [doi:10.1109/TASE.2024.3432405](https://doi.org/10.1109/TASE.2024.3432405).

Original ROS package by Yanran (Alex) Wang. Released under the [MIT License](LICENSE).
