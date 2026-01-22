# consdred_smpc_ros  
**ConsDRED-SMPC for A-Framework-for-Robot-Autonomy (Simulation & Real Flight)**

This repo is a ROS Noetic catkin package that implements **ConsDRED-SMPC**
(“Trustworthy Reinforcement Learning for Quadrotor UAV Tracking Control Systems”, arXiv:2302.11694),
designed to integrate **without modifying** the original:

- https://github.com/Alex-yanranwang/A-Framework-for-Robot-Autonomy

The package supports **both simulator (RViz / Ego-Planner)** and **real flight**
(using `realflight_modules/px4ctrl`) via a unified node and configurable output modes.

---

## 1. Integration notes

- **Zero intrusion**:  
  You do **NOT** need to modify any code in `A-Framework-for-Robot-Autonomy`.
- This repository is a **standalone ROS package**:
  - simply place it into `A-Framework-for-Robot-Autonomy/src/`
  - compile once
  - integrate via launch remapping
- The same codebase supports:
  - **Simulation** → output `SO3Command`
  - **Real flight** → output `PositionCommand` (px4ctrl compatible)

---

## 2. What ConsDRED-SMPC does in this framework

At runtime, the node:

1. Subscribes quadrotor state from odometry  
   - Simulation: simulator odom  
   - Real flight: `/vins_fusion/imu_propagate`
2. Subscribes planner reference
   - Ego-Planner output (`PositionCommand`)
3. Runs **ConsDRED** (constrained distributional RL) to estimate external disturbance
4. Solves **SADF-SMPC QP**
   - lower-block Toeplitz affine disturbance feedback
   - scenario-based stochastic MPC
   - constraints:
     - `max_vel`
     - `max_acc`
     - polyhedral corridor around reference
5. Outputs control command
   - Simulation: `quadrotor_msgs/SO3Command`
   - Real flight: `quadrotor_msgs/PositionCommand`

---

## 3. Build & install (drop into A-Framework)

```bash
cd ~/A-Framework-for-Robot-Autonomy/src
git clone <this_repo_url> consdred_smpc_ros
cd ..
catkin_make
source devel/setup.bash
```

Python deps:

```bash
pip3 install -r src/consdred_smpc_ros/requirements.txt
```

> `cvxpy` is required for the SMPC QP.  
> If it cannot be installed, set `use_smpc_qp: false` in `configs/consdred_smpc_sim.yaml (sim) / configs/consdred_smpc_exp.yaml (exp)` to fall back.

---

## 4. Simulation mode (RViz / Ego-Planner)

### Output mode
`configs/consdred_smpc_sim.yaml (sim) / configs/consdred_smpc_exp.yaml (exp)`:
```yaml
output_mode: so3
```

### Launch
```bash
roslaunch consdred_smpc_ros consdred_smpc_framework.launch drone_id:=0
```

### Topics (aligned with A-Framework simulator)
- Subscribed:
  - `drone_${id}_visual_slam/odom`
  - `drone_${id}_planning/pos_cmd`
- Published:
  - `drone_${id}_so3_cmd`

### IMU
- **Not required in simulation**
- Angular velocity is taken from `Odometry.twist.twist.angular` (fallback)

---

## 5. Real flight integration (px4ctrl) ⭐⭐

### 5.1 px4ctrl (run_ctrl.launch)

Your `run_ctrl.launch`:

```xml
<launch>
  <node pkg="px4ctrl" type="px4ctrl_node" name="px4ctrl" output="screen">
    <remap from="~odom" to="/vins_fusion/imu_propagate" />
    <remap from="~cmd"  to="/position_cmd" />
    <rosparam command="load"
              file="$(find px4ctrl)/config/ctrl_param_fpv.yaml" />
  </node>
</launch>
```

So px4ctrl **subscribes**:
- odom: `/vins_fusion/imu_propagate`
- cmd: `/position_cmd` (`quadrotor_msgs/PositionCommand`)

So ConsDRED-SMPC should publish `PositionCommand` to `/position_cmd`.

---

### 5.2 Avoiding `/position_cmd` conflict (planner vs controller)

Default Ego-Planner also publishes `/position_cmd`.  
To insert ConsDRED-SMPC between planner and px4ctrl:

| Node | Topic |
|---|---|
| Ego-Planner | `/position_cmd_ref` |
| ConsDRED-SMPC | subscribes `/position_cmd_ref` |
| ConsDRED-SMPC | publishes `/position_cmd` |
| px4ctrl | subscribes `/position_cmd` |

**No px4ctrl code change required.**

You should remap planner output:
- `/position_cmd` → `/position_cmd_ref`

---

### 5.3 Launch ConsDRED-SMPC for real flight

```bash
roslaunch consdred_smpc_ros consdred_smpc_realflight.launch   max_vel:=0.5   max_acc:=6.0   mass:=<YOUR_DRONE_MASS>
```

---

## 6. Real-flight parameter checklist (Fast-Drone-250 notes)

### Ego-Planner (`single_run_in_exp.launch`)
- `map_size`: goal must stay within `map_size/2`
- camera intrinsics `fx/fy/cx/cy`: set to your depth camera intrinsics
- `max_vel`: start with **0.5**, do not exceed **2.5**
- `max_acc`: do not exceed **6**
- `flight_type`: `1` RViz goal, `2` waypoints

### Mapping (`advanced_param_exp.xml`)
- `resolution`: >= **0.1 m**
- `obstacles_inflation`: >= **1.5×** drone radius, <= **4× resolution**

### px4ctrl (`ctrl_param_fpv.yaml`)
- `mass`: set to real drone mass
- `hover_percent`: critical for auto takeoff (0.3 for Fast-Drone-250 baseline)
- `gain/Kp`, `gain/Kv`: tune overshoot/response speed
- `rc_reverse`: verify channel direction before flight

⚠️ Keep `max_vel/max_acc/mass` consistent between:
- Ego-Planner
- ConsDRED-SMPC
- px4ctrl

---

## 7. Debug

- Disturbance estimate:
  ```bash
  rostopic echo /consdred/debug/w_mean
  ```
- If QP infeasible:
  - increase `corridor_xyz`
  - reduce `smpc_n_scenarios`
  - reduce `max_vel`

---

## 8. Citation

Please cite the original paper if used in academic work:

- Wang, Yanran, and David Boyle. "Constrained reinforcement learning using distributional representation for trustworthy quadrotor UAV tracking control." IEEE Transactions on Automation Science and Engineering (2024).

---

## Credits

Developed by Yanran (Alex) Wang.

## License
MIT.
