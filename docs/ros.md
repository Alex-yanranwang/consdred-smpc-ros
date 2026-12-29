# ROS 1 integration for ConsDRED-SMPC

This ROS Noetic catkin package connects the ConsDRED disturbance estimator and the SADF-SMPC trajectory tracker to [A-Framework-for-Robot-Autonomy](https://github.com/Alex-yanranwang/A-Framework-for-Robot-Autonomy).

**Validation status.** The standalone experiments ran on macOS. The interface tests use message stubs to check both output modes and the handling of stale inputs. The message fields were checked against the framework's `SO3Command`, `AuxCommand` and `PositionCommand` definitions. ROS Noetic, Gazebo, PX4 and real-world flight tests remain unverified.

## Build and run the simulation

Place a single copy of this package in the workspace under `src/consdred_smpc_ros`. Use a Python interpreter that can import both `rospy` and `torch`. From the root of the catkin workspace, run the following commands.

```bash
source /opt/ros/noetic/setup.bash
python3 -m pip install -r src/consdred_smpc_ros/requirements.txt
catkin_make
source devel/setup.bash
roslaunch consdred_smpc_ros physics_demo.launch case:=1
```

Set `case` to 1, 2 or 3 for the three programmatic external forces in Table III. The [launch file](../launch/physics_demo.launch) requires `so3_quadrotor_simulator` and `quadrotor_msgs`. It starts the quadrotor simulator, the reference trajectory and external force publisher, and the tracking controller. The reference holds the initial position for 2 s after the first control message, follows the reconstructed waypoints and then holds the final position.

Only the simulator receives the applied force through `force_disturbance` in newtons. The controller estimates the disturbance from measurements. The ROS simulator uses its own dynamics. The [standalone results](../results/summary.csv) include a separate drag and noise model and do not describe the ROS experiment.

In the framework version examined here, `planner/plan_manage/launch/simulator.xml` enables `poscmd_2_odom` and comments out the dynamics simulator and the original SO3 nodelet. Running the command-to-odometry bridge alongside the dynamics simulator can bypass the tracking controller. When using an external planner, launch [consdred_smpc_framework.launch](../launch/consdred_smpc_framework.launch) separately and verify that odometry and SO3 commands each have one publisher.

## Topics and coordinate frames

| Topic before remapping | Message | Meaning |
|---|---|---|
| `/odom` | `nav_msgs/Odometry` | Position and linear velocity in the world frame, angular velocity in the body frame. Check the velocity frame when changing odometry sources. |
| `/pos_cmd` or `/pos_cmd_ref` | `quadrotor_msgs/PositionCommand` | Reference position, velocity and acceleration in the world frame, plus yaw and yaw rate |
| `/external_acceleration` | `geometry_msgs/Vector3Stamped` | Wind estimate in the world frame (m/s²), required for `wind_source=external`. Convert VID-Fusion estimates to this convention before publishing. |
| `/consdred/debug/w_mean` | `geometry_msgs/Vector3` | Estimated total external force in the world frame (N), combining the wind estimate and the first ConsDRED residual |
| `/so3_cmd` | `quadrotor_msgs/SO3Command` | Desired attitude and world-frame force. The node adds gravity compensation to the commanded acceleration and multiplies by mass. |
| `/position_cmd` | `quadrotor_msgs/PositionCommand` | Replay output, remapped to `/consdred/replay/position_cmd` by default |

## Controller and estimator settings

The ROS outer loop solves a translational double-integrator model on each axis. It extrapolates the planner reference at constant acceleration and leaves attitude and thrust control to the downstream controller. The node runs inference at 20 Hz. The standalone simulator samples ConsDRED at 16 Hz.

- `odometry` estimates external acceleration from the observed velocity change and the preceding acceleration command.
- `external` consumes a time-stamped wind estimate from the topic above.
- `none` sets the wind estimate to zero.

An empty checkpoint path disables the actor. A missing or incompatible checkpoint raises an error. The current policy takes a 16-dimensional observation. Format 2 predicts 20 consecutive three-axis residuals. The translational MPC consumes all 20 and the debug topic emits only the first combined force. The horizon must be 20 with this checkpoint. The legacy format 1 loader repeats its single prediction for compatibility. Earlier 27-dimensional policies are incompatible.

## Replay and operating limits

The node accepts `PositionCommand` references and performs inference without exploration or online training. It withholds the current command if inputs are stale, the optimization problem is infeasible or a numerical error occurs. A downstream controller may continue applying its last command.

The [realflight launch file](../launch/consdred_smpc_realflight.launch) retains the original interface name and routes output to a separate replay topic by default. The supplied simulation weights have not been validated for flight. Vehicle calibration, timing and failsafe behavior require independent verification before any hardware deployment.
