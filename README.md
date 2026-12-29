# ConsDRED-SMPC for Quadrotor UAV Tracking Control

[Paper](https://doi.org/10.1109/TASE.2024.3432405) · [arXiv](https://arxiv.org/abs/2302.11694) · [Project page](https://alex-yanranwang.github.io/ConsDRED-SMPC.html) · [Project repository](https://github.com/Alex-yanranwang/ConsDRED-SMPC) · [Video](https://youtu.be/Yciyalys6XY)

This repository implements the trajectory tracking framework described in **Constrained Reinforcement Learning Using Distributional Representation for Trustworthy Quadrotor UAV Tracking Control** by Yanran Wang and David Boyle.

The **Constrained Distributional REinforced-Disturbance-estimator (ConsDRED)** estimates the residual aerodynamic disturbance given the quadrotor state and a wind estimate. The **Stochastic Model Predictive Controller (SMPC)** uses **Simplified Affine Disturbance Feedback (SADF)** to track a reference trajectory under external forces.

The standalone simulator supports CPU training and evaluation. A separate ROS 1 package integrates the tracker with [A-Framework-for-Robot-Autonomy](https://github.com/Alex-yanranwang/A-Framework-for-Robot-Autonomy).

## Quick start

Run the following commands from the repository root with Python 3.11 or 3.12. The standalone experiments do not require ROS.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt pytest
./run.sh test
./run.sh eval
./run.sh report
```

Open `runs/eval/report.html` in a browser. The report works offline. The evaluation loads [the trained actor](models/actor.pt) and runs four controllers under three external force conditions for a total of 880 trajectories. For a quick check, run `./run.sh eval --trials 2` before generating the report.

| Command | Purpose | Output |
|---|---|---|
| `./run.sh reproduce` | Train for 1,000 episodes, select the actor on a validation set, evaluate it and generate the report | `runs/reproduction/` |
| `./run.sh train` | Train ConsDRED and save the selected and final actors | `runs/train/` |
| `./run.sh eval` | Evaluate the supplied actor and three baselines on paired trials | `runs/eval/` |
| `./run.sh stress` | Test active constraints and infeasibility in SADF-SMPC | `runs/stress/active.csv` |

Use `./run.sh reproduce runs/another` to choose a different output directory or `PYTHON=/path/to/python ./run.sh test` to select an interpreter. The launcher also recognizes a local `.venv` or a sibling `.venv-consdred312` environment. Default commands preserve the [archived results](results/). See the [tested environment](results/environment.txt) and [ROS 1 integration guide](docs/ros.md).

## Simulated trajectory tracking under programmatic external forces

Table III of the [paper](https://doi.org/10.1109/TASE.2024.3432405) reports tracking performance over successful flights. For each successful trajectory, we compute the root mean square error (RMSE) of the three-dimensional position, then average these RMSE values across flights. The external forces below follow the paper's mass-normalized convention in m/s².

| External force | Successful flights, paper | Successful flights, simulation | RMSE, paper (m) | RMSE, simulation (m) | RMSE, SMPC + wind estimate (m) |
|---|---:|---:|---:|---:|---:|
| $E_{f,1} = [0, 3, 0]$ | 53/60 | 60/60 | 0.16 | 0.1215 | 0.1403 |
| $E_{f,2} = [-3, 3, 0]$ | 67/80 | 80/80 | 0.26 | 0.1744 | 0.1818 |
| $E_{f,3} = [-4, 4, 0]$ | 69/80 | 80/80 | 0.31 | 0.2229 | 0.2116 |

**Scope of the comparison.** The standalone experiment reconstructs the seven-waypoint trajectory, wind estimator and success criteria. It uses a rigid-body simulator, a spline reference and a wind estimator based on velocity and thrust measurements. The original RotorS environment, Kino-JSS trajectories, VID-Fusion recordings and trained policies were unavailable. The supplied weights were trained in this simulator.

Tracking error increases with the magnitude of the external force. ConsDRED-SMPC reduces RMSE relative to SMPC in all three cases. Under $E_{f,3}$, SMPC with the wind estimate alone achieves an RMSE about 1.13 cm lower than ConsDRED-SMPC. The default training run never triggered a constraint-minimizing policy update. These results do not establish the paper's numerical gains over GP-SMPC, constraint convergence or real-world flight performance.

[Experimental protocol and implementation details](docs/reproduction.md) · [Training history](results/training.csv) · [Individual trials](results/trials.csv) · [Summary statistics](results/summary.csv) · [Offline report](results/report.html)

## Training variants

The default actor applies a bounded multiplicative correction to the wind estimate. This implementation choice is documented in the [ConsDRED policy description](docs/reproduction.md#consdred). Use `--direct` to predict the three residual acceleration components directly.

```bash
./run.sh train --seed 11 --out runs/seed11
./run.sh train --seed 23 --out runs/seed23
./run.sh train --direct --out runs/direct
./run.sh train --limit 0.1 --tolerance 0 --out runs/stress-final
./run.sh eval --checkpoint runs/direct/actor.pt --out runs/direct/eval
./run.sh report runs/direct/eval
```

The `--batch` option controls the number of simultaneous episodes. Setting it to 1 gives one policy update per environment step after replay warm-up. The replay minibatch size remains 128. [Archived variants](results/variants/) include weights, training histories and evaluation records.

## Citation

Yanran Wang and David Boyle, “Constrained Reinforcement Learning Using Distributional Representation for Trustworthy Quadrotor UAV Tracking Control,” *IEEE Transactions on Automation Science and Engineering*, vol. 22, pp. 5877–5894, 2025. [doi:10.1109/TASE.2024.3432405](https://doi.org/10.1109/TASE.2024.3432405).

Original ROS package by Yanran (Alex) Wang. Released under the [MIT License](LICENSE).
