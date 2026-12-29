# ConsDRED-SMPC implementation and experimental protocol

The [IEEE paper](https://doi.org/10.1109/TASE.2024.3432405) defines the **Constrained Distributional REinforced-Disturbance-estimator (ConsDRED)** in Algorithm 2 and the **Stochastic Model Predictive Controller (SMPC)** with **Simplified Affine Disturbance Feedback (SADF)** in Algorithm 1. This guide follows the notation in Sections III, IV and VI. The [public manuscript](https://arxiv.org/abs/2302.11694) and [project page](https://alex-yanranwang.github.io/ConsDRED-SMPC.html) provide further context.

## Changes to the original ROS package

The comparison below uses [revision 8fafcc1](https://github.com/Alex-yanranwang/consdred-smpc-ros/tree/8fafcc1523d134c7822ffd1796a03931255650a7) as the starting point.

| Component | Earlier behavior | Current implementation |
|---|---|---|
| Experience replay | The node copied the current state into the next-state field. | The simulator stores a transition after the next measurement and masks the bootstrap term at the end of each episode. |
| State and constraints | The observation included a reference and the previous command. The constraint penalized the estimated force magnitude. | The observation contains the quadrotor state and wind estimate. Separate costs record flight-envelope violations and entry into the constrained unsafe zone. |
| Disturbance feedback | A control input could depend on the disturbance at the same prediction step. | A strictly lower block Toeplitz matrix uses only earlier disturbances. The first input is the first open-loop decision. |
| SO3 command | The node subtracted the external force twice and passed a second-order cone constraint to a quadratic programming solver. | The controller accounts for the disturbance once. The output stage adds gravity compensation and converts acceleration to force. |
| Message fields | The node wrote `current_yaw` at the top level of the message. | The adapter uses `aux.current_yaw` as specified by `AuxCommand.msg`. |
| Configuration | Several YAML keys differed from their parameter names. The flight profile enabled exploration. | The node uses matching parameters, registers the Python package through `catkin_python_setup()` and runs inference separately from training. |

## Quadrotor dynamics

[physics.py](../src/consdred_smpc_ros/physics.py) implements the six-degree-of-freedom rigid-body model in Eq. (1). The 13-dimensional state consists of the world-frame position and velocity, the body-to-world quaternion in scalar-first order, and the body-frame angular velocity. The control input consists of collective thrust and three body torques.

The integrator uses the midpoint angular velocity, the rotation exponential and the gyroscopic coupling term. The mass of 0.98 kg and principal moments of inertia of (0.00264, 0.00264, 0.00496) kg·m² come from the framework's `Quadrotor.cpp`. The world frame has a positive upward axis and gravitational acceleration of 9.81 m/s² downward. The simulator omits motor and propeller dynamics.

## SADF-SMPC

[flight.py](../src/consdred_smpc_ros/mpc/flight.py) and [sadf.py](../src/consdred_smpc_ros/mpc/sadf.py) implement a decoupled hover linearization of Eq. (2) and the control parameterization in Eqs. (9)–(11). The two horizontal models use position, velocity, tilt scaled by gravity and its time derivative. The vertical model uses position and velocity. A separate feedback law tracks zero yaw. Matrix exponentials give the discrete-time dynamics under zero-order hold.

For the 20-step prediction horizon, the controller uses all 19 causal feedback lags. The three axes form diagonal feedback blocks. The controller absorbs the mean disturbance into the open-loop decisions and uses centered disturbances for feedback. This preserves the first-move identity $u_{0|k}=v_{0|k}$ in Algorithm 1.

The implementation approximates the expected cost with three pairs of opposite disturbance sequences per axis, each with amplitude 0.25 m/s². It penalizes tracking errors and control inputs, multiplies the terminal state weights by four and reduces the terminal position corridor to 80% of its stage width. These weights, scenario counts and terminal bounds are implementation choices.

The paired scenarios separate the nominal and feedback terms in the quadratic objective. The solver first checks the unconstrained optimum against every sampled bound. If a bound is active, OSQP solves for both sets of decision variables. The solver rescales the problem using the Hessian and adds the most violated constraint at each iteration. If OSQP stalls, SLSQP solves the same constrained problem. The implementation checks all bounds before accepting a solution and reports infeasibility explicitly.

The sampled constraints cover a finite set of disturbances. This implementation uses a different solver from ACADOS and does not establish robust feasibility or the input-to-state stability guarantees of the paper.

## ConsDRED

The [learning module](../src/consdred_smpc_ros/rl/) models the Constrained Distributional Markov Decision Process (CDMDP) in Section III-B. Each observation combines the 13-dimensional quadrotor state and the three components of the wind estimate $e_f$. The actor predicts a residual aerodynamic disturbance. The controller holds that prediction constant over the horizon.

Three critic heads approximate the return distributions for the reward and two constraint functions. Each head predicts 16 quantiles. Training uses the quantile Huber loss, target networks, experience replay and deterministic policy gradients.

The policy improvement step follows Eq. (8) and lines 10–13 of Algorithm 2. When both estimated constraint returns satisfy $J_g^i \leq b_i + \tau_c$, the actor maximizes the expected reward return. Otherwise, it minimizes the mean estimated return of the violated constraints. This resolves an inconsistency between the surrounding prose and the pseudocode in Section IV-A. The update uses discounted critic estimates. The evaluation counts observed violations.

### Disturbance estimation

The default actor applies the following componentwise correction, with accelerations in m/s².

```text
w = 1.5 tanh(0.6 e_f tanh(network(s)) / 1.5)
```

This bounded multiplicative correction vanishes when the wind estimate is zero. It is a modeling choice for this reconstruction. The `--direct` variant predicts the three residual components directly. Both variants reuse one prediction across the horizon. The simulator passes the actor measurements from the preceding interval and excludes the true applied disturbance from its inputs.

### Reward and constraints

The [simulation loop](../src/consdred_smpc_ros/simulation.py) evaluates Eq. (12) with the diagonal weights in Section VI-A. The position, velocity, quaternion and angular velocity weights in $H_1$ are 0.025, 0.001, 0.0025 and 0.00001. Each control weight in $H_2$ is 0.000125. The reference uses the identity quaternion and zero angular velocity. The reward calculation aligns the quaternion signs.

Each sampled step contributes one unit to each applicable constraint.

1. The quadrotor leaves the position bounds $[0,6] \times [0,5.5] \times [0,2]$ m or its speed exceeds 12 m/s.
2. The quadrotor enters the constrained unsafe zone in the reconstructed scenario.

## Training protocol

[train.py](../src/consdred_smpc_ros/train.py) uses the parameters in Table II and the sampling rates in Section VI-A.

| Parameter | Setting |
|---|---|
| Actor and critic hidden layers | 2 layers of 32 neurons each |
| Actor and critic learning rates | 0.001 each |
| Discount factor | 0.998 |
| Replay memory capacity | 1,000,000 transitions |
| Minibatch size | 128 |
| Training duration | 1,000 episodes of 200 learning steps |
| State sampling for ConsDRED | 16 Hz |
| MPC sampling period and horizon | 50 ms and 20 steps |

Training samples each horizontal component of the external acceleration independently and uniformly from [−3, 3] m/s². The simulator integrates at 80 Hz and holds the latest output between updates of the 16 Hz estimator and 20 Hz controller. By default, each learning step collects 20 simultaneous transitions and performs one update after replay warm-up, for 9,994 updates in total. The paper does not specify this parallel update schedule.

The default constraint limit $b_i=50$ follows the line in Fig. 3. The tolerance $\tau_c=5$ is one of the values in Fig. 4. The exploration noise has a standard deviation of 0.35 m/s². The target network update coefficient is 0.005.

## Simulated trajectory tracking under programmatic external forces

[scenario.py](../src/consdred_smpc_ros/scenario.py) specifies the reconstructed seven-waypoint trajectory in Fig. 2. A clamped cubic spline reaches the final waypoint at 11.9 s, followed by 0.6 s of hovering. The trajectory crosses the external disturbance zone twice. The zone spans `1.25 < y < 3.25` m. Within this band the constrained unsafe zone also satisfies `0.38 < x − y < 1.4` m.

The simulator adds linear drag and acceleration noise with standard deviation 0.08 m/s². The wind estimator uses the observed change in velocity and integrated thrust. Its gain varies between 0.55 and 0.85, its measurement noise has standard deviation 0.12 m/s² and its low-pass filter coefficient is 0.35. These assumptions replace unavailable geometry and sensor records. The standalone simulator runs independently of Kino-JSS, RotorS and VID-Fusion.

### Policy selection and evaluation

The default training seed is 7. The validation wind and simulation seeds are 1000007 and 2000007. Every 20 episodes, the current actor runs on 48 fixed validation trajectories. The selection rule favors the highest mean reward among feasible candidates. If every candidate violates a limit, the rule minimizes the largest excess first. The default run selected the actor at episode 180.

Evaluation disables exploration and parameter updates. The seeds for the three external forces are 3100001, 3100002 and 3100003. Controllers share the seed within each condition. Their trajectories determine when they enter the disturbance zone and how long the force acts.

### Tracking metrics

- **Successful flights.** A trajectory must stay above ground, keep its peak position error below 2 m and finish within 0.30 m of the destination. Table III, footnote 9, uses completion without a crash. The numerical thresholds and fixed duration are specific to this simulation.
- **Tracking position error.** Each sample gives the Euclidean distance between the measured and reference positions. The per-trajectory RMSE uses 200 samples at 16 Hz. The `rmse_success` column averages over successful trajectories as in footnote 10. It is empty if none succeeded. The `rmse_all` column includes failed attempts.
- **Accumulative tracking error.** The `sum_error` field sums the 200 distances. The sampling convention for the published accumulative error is unavailable. The fixed 12.5 s duration also precludes a comparison of operation times.
- **Constrained return.** The `constraint` field sums the two undiscounted violation counts. The reconstructed zone geometry and task duration affect its comparability with the published “Cons. return” column.

## Results across training variants

The following RMSE values in meters include **all attempted trajectories**. The [README comparison](../README.md#simulated-trajectory-tracking-under-programmatic-external-forces) uses successful trajectories only. File prefixes `F1`, `F2` and `F3` correspond to the external forces $E_{f,1}$, $E_{f,2}$ and $E_{f,3}$ in Table III.

| Controller or training variant | $E_{f,1}$ | $E_{f,2}$ | $E_{f,3}$ | Setting |
|---|---:|---:|---:|---|
| ConsDRED-SMPC | 0.1215 | 0.1744 | 0.2229 | Seed 7 |
| ConsDRED-SMPC | 0.1215 | 0.1744 | 0.2231 | Seed 11 |
| ConsDRED-SMPC | 0.1214 | 0.1741 | 0.2226 | Seed 23 |
| Direct residual prediction | 0.2154 | 0.2535 | 0.2906 | Multiplicative correction disabled |
| Tighter constraint limit | 0.2128 | 0.2579 | 0.3073 | $b_i=0.1$, $\tau_c=0$ |
| SMPC + wind estimate | 0.1403 | 0.1818 | 0.2116 | Wind estimator alone, zero residual |
| SMPC | 0.3888 | 0.5238 | 0.7143 | No disturbance compensation, 0 of 80 successful flights under $E_{f,3}$ |
| PD | 0.2594 | 0.3550 | 0.4550 | Proportional–derivative control with feedforward and an attitude loop |

The mean violation counts for ConsDRED-SMPC were 0, 3.80 and 9.675. Table III reports constrained returns of 18, 33 and 40. Under the second and third external forces, SMPC with the wind estimate alone recorded fewer violations, averaging 1.81 and 6.83. This comparison excludes several published baselines and the real-world experiments in Table V. It cannot verify the reported 70% improvement over GP-SMPC.

### Constraint activation

The default run never entered the constraint-minimizing branch of Algorithm 2. Lowering the limit to 0.1 with zero tolerance triggered 5,947 constraint updates. The mean validation violation count still exceeded 0.1. See the [training records](../results/variants/stress-final/training.csv).

In the default tracking experiment, the unconstrained optima satisfied the sampled MPC bounds. A separate [SADF-SMPC test](../results/active.csv) tightened the horizontal tilt-equivalent acceleration limit. At 5 m/s², the three trajectories required joint constrained optimization in 4, 7 and 30 control periods. At 4 m/s², the corresponding counts were 27, 26 and 90. The 3 m/s² batch encountered infeasible constraints. These tests are separate from the main evaluation.

A numerical replication of the original experiments would require the time-stamped reference trajectories, Gazebo world and external force plugin, sensor estimates and delays, vehicle calibration, simulation-to-flight training schedule and metric definitions used in the paper.
