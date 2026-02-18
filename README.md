## ConsDRED-SMPC for A-Framework-for-Robot-Autonomy (Simulation & Real Flight)

This repository is a ROS Noetic catkin package that implements **ConsDRED-SMPC**
(*Trustworthy Reinforcement Learning for Quadrotor UAV Tracking Control Systems*, IEEE Transactions on Automation Science and Engineering, 2024, 22: 5877-5894),
designed to integrate **without modifying** the original framework:

- https://github.com/Alex-yanranwang/A-Framework-for-Robot-Autonomy

The package supports **both simulator (RViz / Ego-Planner)** and **real-flight**
experiments (using `realflight_modules/px4ctrl`) via a unified node and configurable output modes.

---

## 1. Integration notes

- **Zero intrusion**  
  No modification to any code in `A-Framework-for-Robot-Autonomy` is required.
- This repository is a **standalone ROS package**:
  - place it into `A-Framework-for-Robot-Autonomy/src/`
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

Python dependencies:

```bash
pip3 install -r src/consdred_smpc_ros/requirements.txt
```

---
## Citation
Please cite the original paper if used in academic work:
<div class="container is-max-desktop content">
<pre><code>@article{wang2024constrained,
      title={Constrained Reinforcement Learning Using Distributional Representation for Trustworthy Quadrotor UAV Tracking Control},
      author={Wang, Yanran and Boyle, David},
      journal={IEEE Transactions on Automation Science and Engineering},
      year={2025},
      volume={22},
      number={},
      publisher={IEEE},
      pages={5877-5894},
      doi={10.1109/TASE.2024.3432405}
    }</code></pre>
</div>

---
## Credits

Developed by **Yanran (Alex) Wang**.

## License

MIT License.
