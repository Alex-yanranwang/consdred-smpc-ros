# Reconstructing Table III

[Wang and Boyle](https://doi.org/10.1109/TASE.2024.3432405) report simulated trajectory tracking under programmatic external forces in Table III. The reference is the IEEE paper, particularly Algorithms 1 and 2, Tables II and III, Fig. 2, Section VI and footnotes 9 and 10. The [public manuscript](https://arxiv.org/abs/2302.11694) and [project repository](https://github.com/Alex-yanranwang/ConsDRED-SMPC) provide further context.

This experiment uses a reconstructed scene. It cannot establish numerical equivalence with the original RotorS experiment or validate real-world flight performance. [The comparison file](../results/table_iii.csv) contains all 27 published rows in long format. Only PD, SMPC and ConsDRED-SMPC have corresponding simulations. SMPC with the simulated wind estimate is a separate diagnostic. It does not supply the VID-Fusion measurements used in the paper.

## Protocol audit

| Item | Source | Implementation |
|---|---|---|
| State and action | Eqs. (1), (2), (4), Fig. 1 | 13 rigid-body states and 3 components of the wind estimate. The actor predicts a separate aerodynamic disturbance for each MPC interval. |
| Learning and control | Table II, Section VI-A | 16 Hz measurements and rewards, 50 ms MPC sampling period, 20 control intervals. The 80 Hz integration clock synchronizes both rates. |
| Networks | Table II | Fully connected actor and distributional critics, two hidden layers of 32 neurons each. Both learning rates are 0.001. |
| Learning schedule | Table II, Algorithm 2 | Discount factor 0.998, replay capacity 1,000,000, minibatch size 128, 1,000 sequential episodes of 200 steps each. |
| Training force | Section VI-A | Horizontal components sampled independently from a uniform distribution on [−3, 3] m/s² per episode. The distribution and holding time are assumptions. |
| Constraints | Section VI-A | One count per violated constraint per 1/16 s. Position in the box from (0, 0, 0) to (6, 5.5, 2) m and speed at most 12 m/s form one constraint. Entry into the constrained unsafe zone forms the second. |
| Programmatic external forces | Section VI-B, Table III | [0, 3, 0], [−3, 3, 0] and [−4, 4, 0] m/s². The third row group is labeled E_f,3 in the table body. |
| Trial counts | Table III | 60, 80 and 80 per controller, with a common random seed across controllers in each case. |
| Success and position error | Table III, footnotes 9 and 10 | Reach the destination without a collapse. Compute one 3-D position RMSE per successful flight and then average across successful flights. See the operational definition below. |

## Plant, reference trajectory and observations

[physics.py](../src/consdred_smpc_ros/physics.py) integrates Eq. (1) in world-up axes. The quaternion is scalar first. The control command contains collective thrust and three body torques. The plant integrates angular velocity with a midpoint rule and updates attitude with a rotation exponential. Programmatic external forces use the mass-normalized units in Section VI. The ROS publisher converts them to newtons once.

The mass of 0.98 kg and diagonal inertia (0.00264, 0.00264, 0.00496) kg·m² follow the [robot autonomy framework](https://github.com/Alex-yanranwang/A-Framework-for-Robot-Autonomy). Four rotor speeds respond to the allocated command before the rigid-body update. The arm length (0.17 m), thrust coefficient (8.54858 × 10⁻⁶), moment ratio (0.016 m), upper speed (838 rad/s), and rise and fall time constants (12.5 and 25 ms) come from the [RotorS Hummingbird model](https://github.com/ethz-asl/rotors_simulator/blob/master/rotors_description/urdf/hummingbird.xacro). This combination is a surrogate vehicle. The paper does not identify all simulator parameters.

[scenario.py](../src/consdred_smpc_ros/scenario.py) maps the visible plan view in Fig. 2 to the flight envelope. Seven approximate reference waypoints, assumed altitudes and knot times are recorded in [run.json](../results/run.json). Two quintic splines meet at rest at the fourth waypoint. The last reference is held after 11.9 s. This construction substitutes for the missing Kino-JSS trajectories. The two passes through the horizontal band 1.13 < y < 3.11 m use the same world-frame force. Within that band the unsafe parallelogram has width 1.28 m and its left edge joins (1.96, 1.13) to (3.60, 3.11) m. The physical obstacles, contact geometry and camera streams are unavailable. The unsafe region incurs a cost and does not cause a simulated crash.

The plant starts with Gaussian position and velocity perturbations (standard deviations 0.012 m and 0.018 m/s). It adds linear drag with coefficient 0.06 per second and acceleration noise with standard deviation 0.08 m/s². The causal wind observer subtracts integrated specific thrust and gravity from measured velocity changes. It uses a per-flight gain sampled uniformly from [0.55, 0.85], Gaussian noise with standard deviation 0.12 m/s² and filter coefficient 0.35. The policy has no access to the disturbance zone or applied external force. The observer is a proxy for VID-Fusion.

## Algorithm 1 and SADF-SMPC

[flight.py](../src/consdred_smpc_ros/mpc/flight.py) uses a discrete hover linearization of Eq. (1). Each lateral model consists of position, velocity, tilt scaled by gravity and its derivative. The vertical model uses position and velocity. The yaw loop tracks zero heading. The translational and rotational input transformation includes gyroscopic compensation. The policy outputs 20 three-axis residuals, one per transition from state 0 through state 20. The implementation adds the current wind estimate to each residual once. The terminal state has no subsequent control interval. Only the first command reaches the plant.

[sadf.py](../src/consdred_smpc_ros/mpc/sadf.py) condenses Eqs. (9)–(11). Each axis uses a strictly lower triangular Toeplitz disturbance-feedback matrix with 19 lags. The mean disturbance enters the nominal dynamics. Centering the innovations absorbs the mean feedback term into the open-loop decision and leaves the first move unchanged. The expected quadratic cost uses the full diagonal covariance for independent symmetric innovations of magnitude 0.25 m/s². For each constrained row, the exact worst-case excursion over the assumed innovation box is the sum of the absolute responses to its coordinate directions. A violated bound adds a supporting vertex to the joint optimization over feedback and open-loop variables. The solver checks the whole box again after each solve.

The experiment uses the ACADOS dense HPIPM interface for the condensed quadratic problem. The code can also evaluate the unconstrained solution by linear algebra and solve active box constraints with Clarabel. The separate ROS outer loop retains its sampled translational model with OSQP and SLSQP. The diagonal feedback structure, hover linearization, uncertainty support, weights in flight.py, actuator bounds, 3 m position corridor, terminal multiplier of four and terminal corridor factor of 0.8 are implementation choices. The paper does not provide the original ACADOS problem files or terminal set. The box calculation applies to the specified linearized problem only.

## Algorithm 2 and ConsDRED

[train.py](../src/consdred_smpc_ros/train.py) collects one transition per step, including the successor measurement, both costs and a terminal flag at step 200. The [agent](../src/consdred_smpc_ros/rl/consdred_agent.py) masks the terminal bootstrap. It starts updating when 128 transitions are available, giving 199,873 updates. Every action during training uses independent zero-mean Gaussian parameter noise with standard deviation 0.05. Evaluation freezes the actor and disables exploration. The actor has 60 bounded outputs with a 1.5 m/s² component limit. The v1 checkpoint loader preserves the earlier three-component interface for comparison.

The distributional critic uses a separate 16-quantile head for the reward and each constraint. The quantile Huber loss approximates distributional TD learning with one update per step and Polyak coefficient 0.005. The default gradient steps use SGD. The separate Adam runs test sensitivity to the optimizer. These choices and the number of quantiles are unspecified by Table II.

The actor maximizes the expected reward when both estimated constraint returns satisfy the relaxed limits. Otherwise it minimizes the mean of the violated returns. This follows Eq. (8) and Algorithm 2, lines 10–13. The adjacent paragraph in Section IV-A reverses those branches. The constraint limit of 50 follows Fig. 3 and the tolerance of 5 is one of the values in Fig. 4. Neither is identified as the unique Table III setting.

The immediate reward follows Eq. (12). The diagonal weights for position, velocity, quaternion and body rates are 0.025, 0.001, 0.0025 and 0.00001. All four command weights are 0.000125. Quaternions are aligned before subtraction. The attitude reference is the identity and the rate reference is zero. Training is entirely simulated. The original transfer to real-world learning within the 1,000 episodes cannot be recovered without the transfer point and training records.

## Evaluation and reporting

- Training seeds 7, 11 and 23 each yield a final policy after 1,000 episodes. [Validation](../results/validation.csv) uses 48 common random training-range winds from seed 1000007 with simulation seed 2000007. The ordering minimizes excess discounted constraint return first, maximizes completed flights second, then minimizes all-flight RMSE. This seed selection is an additional reproducibility convention. The selection rule never reads the published outcomes.
- Evaluation uses seeds 3100001, 3100002 and 3100003. A flight completes on first entry into a sphere of radius 0.15 m around the destination on the last leg. A ground strike or inversion represents collapse. A flight that has not arrived after 45 s times out. There is no tracking error cutoff. The [sensitivity study](../results/sensitivity.csv) varies only the assumed goal radius.
- For each flight the simulator records the position error norm every 1/16 s up to the stop event. The RMSE is the square root of the mean squared norm. The successful-flight means give each successful flight equal weight, regardless of duration. Variances use the population convention. Empty successful subsets have blank statistics.
- Only the RMSE aggregation is explicit in footnote 10. The comparison applies the same subset to time, accumulated error and constraint return. The accumulated error proxy sums the sampled distances. The constraint return proxy adds the two discounted sums of unit costs from Eq. (3). The raw undiscounted counts and separate discounted channels remain available. The paper does not specify the accumulation grid, variance convention or how Table III combines the two constraints.
- [samples.npz](../results/samples.npz) stores errors and both violation indicators for every flight. For each key, use the first `samples` entries of the corresponding row from [trials.csv](../results/trials.csv). Remaining entries are zero padding. [profiles.npz](../results/profiles.npz) gives mean and variance of successful trajectories on 1,100 uniformly spaced normalized time points as a diagnostic inspired by Fig. 5. Interpolation does not affect any table statistic.
- [table_iii.py](../src/consdred_smpc_ros/table_iii.py) contains the published values exclusively for post-processing. Deltas are simulation minus paper. Blank cells indicate missing published entries, absent controllers or no successful trials. The [offline report](../results/report.html) shows the primary policy. The [earlier implementation and archived results](https://github.com/Alex-yanranwang/consdred-smpc-ros/tree/051fbd5/results) remain available for comparison.

## Sensitivity to training and arrival criteria

Each cell below shows successful flights / attempts and mean successful-flight RMSE in meters. A dash denotes an empty successful subset. The default radius is 0.15 m. The selected policy is the final SGD checkpoint from training seed 11. Only the three SGD runs enter the validation rule. See the [per-run archives](../results/variants/) and [model selection records](../results/validation.csv).

| Training method | Seed | First force | Second force | Third force | Constraint updates |
|---|---:|---:|---:|---:|---:|
| SGD | 7 | 0/60 · — | 0/80 · — | 0/80 · — | 0 |
| SGD | 11 | 60/60 · 0.1302 | 80/80 · 0.1656 | 80/80 · 0.1974 | 0 |
| SGD | 23 | 32/60 · 0.1823 | 36/80 · 0.1834 | 38/80 · 0.1951 | 0 |
| Adam | 7 | 59/60 · 0.2388 | 80/80 · 0.2791 | 80/80 · 0.2906 | 0 |
| Adam | 11 | 60/60 · 0.1743 | 80/80 · 0.2026 | 80/80 · 0.2282 | 0 |
| Adam | 23 | 0/60 · — | 0/80 · — | 0/80 · — | 0 |

The following experiment holds the selected policy and all trial seeds fixed. The only change is the destination radius. Its effects on flight time and RMSE arise because the first arrival ends the flight.

| Radius | First force | Second force | Third force |
|---|---:|---:|---:|
| 0.10 m | 60/60 · 0.1304 | 80/80 · 0.1624 | 80/80 · 0.1927 |
| 0.15 m | 60/60 · 0.1302 | 80/80 · 0.1656 | 80/80 · 0.1974 |
| 0.30 m | 60/60 · 0.1289 | 80/80 · 0.1625 | 80/80 · 0.1963 |

## Interpretation of the differences

The selected policy completed 220 of 220 flights. The paper reports 189 of 220. Changing the destination radius from ten to thirty centimeters did not change the selected policy’s success counts. The fixed reference, lack of obstacle contacts, simplified observer and limited initial perturbations reduce the range of conditions being tested. The successful-flight RMSE variances in this reconstruction are substantially smaller than the published values. Lower simulated RMSE does not imply a better controller than the one in the paper.

| Statistic | First force | Second force | Third force |
|---|---:|---:|---:|
| Operation time, paper (s) | 10.89 | 14.11 | 11.87 |
| Operation time, simulation (s) | 11.03 | 11.48 | 11.75 |
| Accumulated error, paper (m) | 5.52 | 9.89 | 11.98 |
| Sum of distances at 16 Hz (m) | 20.70 | 26.26 | 31.13 |
| Constraint return, paper | 18 | 33 | 40 |
| Discounted sum of both cost channels | 0.00 | 4.37 | 7.09 |
| Undiscounted violation count | 0.00 | 5.85 | 9.50 |

In the 880 paired trials, the portable and ACADOS backends produced identical success masks and flight durations. The largest absolute per-flight RMSE difference was below 6 × 10⁻¹⁵ m. No stage or terminal bound required a constrained solve in the main experiment. The [separate stress test](../results/active.csv) tightens the horizontal tilt-equivalent acceleration bound to 5, 4 and 3 m/s². Both backends completed the same six of nine cases and identified infeasibility in the other three. No failed solve is counted as a completed flight.

**Learning limitations.** All six runs stayed on the reward branch of Algorithm 2. The two critics for constraint returns remained below the switching threshold in these experiments. This does not demonstrate convergence when a constraint is violated. The SGD reward critic was also poorly calibrated. Its final predicted mean at seed 11 was positive (0.119), although Eq. (12) permits only nonpositive rewards. The [seed 23 training log](../results/variants/seed23/training.csv) shows severe value divergence, with a final estimate above eight million. All six checkpoints and their evaluations are retained. The published learning curves and comparative gains cannot be inferred from the selected actor’s tracking error.
