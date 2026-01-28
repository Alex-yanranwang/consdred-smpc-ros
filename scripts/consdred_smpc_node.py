#!/usr/bin/env python3
"""ConsDRED-SMPC ROS node.

Developed by Yanran (Alex) Wang.

Supports:
  - Simulation: publish quadrotor_msgs/SO3Command (EGO-planner simulator style)
  - Real flight: publish quadrotor_msgs/PositionCommand for px4ctrl

SMPC is implemented as a scenario QP with a lower-block Toeplitz affine disturbance
feedback (SADF) structure.
"""
import os
import math
import numpy as np
import rospy

from nav_msgs.msg import Odometry, Path
from geometry_msgs.msg import Vector3
from quadrotor_msgs.msg import SO3Command, PositionCommand

from consdred_smpc_ros.rl.consdred_agent import ConsDREDAgent, ConsDREDConfig
from consdred_smpc_ros.mpc.tracker import SimpleTracker
from consdred_smpc_ros.mpc.qp_backend import try_solve_qp_smoothing
from consdred_smpc_ros.mpc.sadf_smpc_qp import SADFSMPCQP
from consdred_smpc_ros.ros.so3_command import build_so3_command_from_force
from consdred_smpc_ros.ros.position_command import build_position_command
from consdred_smpc_ros.ros.msg_adapters import (
    odom_to_pvq,
    odom_to_omega_fallback,
    path_to_ref_pv,
    poscmd_to_ref_pva,
)

# Optional Ego-Planner Bspline ref
try:
    from traj_utils.msg import Bspline
    HAS_BSPLINE = True
except Exception:
    Bspline = None
    HAS_BSPLINE = False


class ConsDREDSMPCNode:
    """ConsDRED-SMPC ROS node supporting both simulator and realflight pipelines.

    output_mode:
      - "so3"     : publish quadrotor_msgs/SO3Command (EGO-planner simulator style)
      - "pos_cmd" : publish quadrotor_msgs/PositionCommand (px4ctrl realflight style)
    """
    def __init__(self):
        rospy.init_node("consdred_smpc", anonymous=False)

        # --- runtime
        self.control_rate_hz = float(rospy.get_param("~control_rate_hz", 20.0))
        self.dt = 1.0 / max(self.control_rate_hz, 1e-6)
        self.horizon = int(rospy.get_param("~mpc_horizon", 20))

        # --- integration modes
        self.output_mode = str(rospy.get_param("~output_mode", "so3")).strip().lower()
        if self.output_mode not in ("so3", "pos_cmd"):
            rospy.logwarn("Unknown output_mode=%s, fallback to so3", self.output_mode)
            self.output_mode = "so3"

        self.use_bspline_ref = bool(rospy.get_param("~use_bspline_ref", False))
        if self.use_bspline_ref and not HAS_BSPLINE:
            rospy.logwarn("use_bspline_ref requested but traj_utils/Bspline not available; disabling.")
            self.use_bspline_ref = False

        # --- constraints (align with ego_planner launch params)
        self.max_vel = float(rospy.get_param("~max_vel", rospy.get_param("~max_vel_x", 0.5)))
        self.max_acc = float(rospy.get_param("~max_acc", 6.0))

        # corridor around reference (QP-friendly box polyhedron)
        self.corridor_xyz = np.array(rospy.get_param("~corridor_xyz", [1.0, 1.0, 0.6]), dtype=np.float32)

        # --- vehicle parameters (align with px4ctrl ctrl_param_fpv.yaml)
        self.mass = float(rospy.get_param("~mass", 1.0))
        self.gravity = float(rospy.get_param("~gravity", 9.81))
        self.yaw_ref = float(rospy.get_param("~yaw_ref", 0.0))

        # --- tracker/QP settings
        self.use_smpc_qp = bool(rospy.get_param("~use_smpc_qp", True))
        self.smpc_n_scenarios = int(rospy.get_param("~smpc_n_scenarios", 16))
        self.smpc_w_std = np.array(rospy.get_param("~smpc_w_std", [0.5, 0.5, 0.8]), dtype=np.float32)

        self.smpc_Qp = float(rospy.get_param("~smpc_Qp", 10.0))
        self.smpc_Qv = float(rospy.get_param("~smpc_Qv", 2.0))
        self.smpc_R = float(rospy.get_param("~smpc_R", 0.1))
        self.smpc_Ra = float(rospy.get_param("~smpc_Ra", 0.1))

        # Toeplitz feedback settings
        self.sadf_lags = int(rospy.get_param("~sadf_lags", 5))
        self.sadf_L_min = float(rospy.get_param("~sadf_L_min", -0.5))
        self.sadf_L_max = float(rospy.get_param("~sadf_L_max", 0.5))

        # fallback PD tracker gains
        self.kp_pos = float(rospy.get_param("~kp_pos", 6.0))
        self.kd_vel = float(rospy.get_param("~kd_vel", 4.0))
        self.qp_u_max = float(rospy.get_param("~qp_u_max", 15.0))  # for optional smoothing

        # --- ConsDRED RL settings
        self.device = str(rospy.get_param("~device", "cpu"))
        self.n_quantiles = int(rospy.get_param("~n_quantiles", 32))
        self.gamma = float(rospy.get_param("~gamma", 0.99))
        self.tau_polyak = float(rospy.get_param("~tau_polyak", 0.005))
        self.actor_lr = float(rospy.get_param("~actor_lr", 1e-4))
        self.critic_lr = float(rospy.get_param("~critic_lr", 1e-3))
        self.batch_size = int(rospy.get_param("~batch_size", 256))
        self.replay_size = int(rospy.get_param("~replay_size", 200000))
        self.exploration_noise = float(rospy.get_param("~exploration_noise", 0.1))
        self.cost_limit = float(rospy.get_param("~cost_limit", 0.05))
        self.tolerance_eta = float(rospy.get_param("~tolerance_eta", 0.0))

        self.train_online = bool(rospy.get_param("~train_online", True))
        self.checkpoint_dir = os.path.expanduser(str(rospy.get_param("~checkpoint_dir", "~/.ros/consdred_smpc/checkpoints")))
        self.checkpoint_every_steps = int(rospy.get_param("~checkpoint_every_steps", 2000))
        self.checkpoint_path = str(rospy.get_param("~checkpoint_path", ""))

        # reward/cost shaping
        self.reward_w_pos = float(rospy.get_param("~reward_w_pos", 1.0))
        self.reward_w_vel = float(rospy.get_param("~reward_w_vel", 0.1))
        self.cost_w_force = float(rospy.get_param("~cost_w_force", 0.05))

        # --- ROS IO
        self.odom = None
        self.pos_cmd = None
        self.path_ref = None
        self.bspline_ref = None

        # For realflight, recommend subscribing a dedicated reference topic to avoid conflict:
        #   planner publishes -> /position_cmd_ref
        #   this node publishes -> /position_cmd (consumed by px4ctrl)
        self.topic_pos_cmd_in = "/pos_cmd" if self.output_mode == "so3" else "/pos_cmd_ref"
        self.topic_pos_cmd_out = "/so3_cmd" if self.output_mode == "so3" else "/position_cmd"

        self.sub_odom = rospy.Subscriber("/odom", Odometry, self.cb_odom, queue_size=10)
        self.sub_path = rospy.Subscriber("/reference_path", Path, self.cb_path, queue_size=1)

        self.sub_pos_cmd = rospy.Subscriber(self.topic_pos_cmd_in, PositionCommand, self.cb_pos_cmd, queue_size=10)

        if self.use_bspline_ref:
            self.sub_bspline = rospy.Subscriber("/ego_planner/bspline", Bspline, self.cb_bspline, queue_size=1)

        if self.output_mode == "so3":
            self.pub_cmd = rospy.Publisher(self.topic_pos_cmd_out, SO3Command, queue_size=10)
        else:
            self.pub_cmd = rospy.Publisher(self.topic_pos_cmd_out, PositionCommand, queue_size=10)

        self.pub_w_mean = rospy.Publisher("/consdred/debug/w_mean", Vector3, queue_size=10)
        self.pub_w_std = rospy.Publisher("/consdred/debug/w_std", Vector3, queue_size=10)

        # --- build RL agent
        # Observation: x(13) + ref(p,v,a,yaw,yaw_dot=3+3+3+2=11) + u_prev(3) => 27 by default
        self.obs_dim = int(rospy.get_param("~obs_dim", 27))
        self.act_dim = int(rospy.get_param("~disturbance_dim", 3))
        self.act_limit = float(rospy.get_param("~act_limit", 10.0))

        cfg = ConsDREDConfig(
            obs_dim=self.obs_dim,
            act_dim=self.act_dim,
            act_limit=self.act_limit,
            n_quantiles=self.n_quantiles,
            gamma=self.gamma,
            tau_polyak=self.tau_polyak,
            actor_lr=self.actor_lr,
            critic_lr=self.critic_lr,
            batch_size=self.batch_size,
            replay_size=self.replay_size,
            exploration_noise=self.exploration_noise,
            cost_limit=self.cost_limit,
            tolerance_eta=self.tolerance_eta,
            device=self.device,
        )
        self.agent = ConsDREDAgent(cfg)

        if self.checkpoint_path:
            try:
                self.agent.load(self.checkpoint_path, map_location=self.device)
                rospy.loginfo("Loaded ConsDRED checkpoint: %s", self.checkpoint_path)
            except Exception as e:
                rospy.logwarn("Failed to load checkpoint %s: %s", self.checkpoint_path, e)

        # --- build controllers
        self.simple_tracker = SimpleTracker(
            mass=self.mass, gravity=self.gravity,
            kp_pos=self.kp_pos, kd_vel=self.kd_vel, u_max=self.qp_u_max
        )
        self.smpc = SADFSMPCQP(
            dt=self.dt, horizon=self.horizon, mass=self.mass,
            max_vel=self.max_vel, max_acc=self.max_acc,
            corridor_xyz=self.corridor_xyz,
            n_scenarios=self.smpc_n_scenarios,
            w_std=self.smpc_w_std,
            Qp=self.smpc_Qp, Qv=self.smpc_Qv, R=self.smpc_R, Ra=self.smpc_Ra,
            lags=self.sadf_lags, L_min=self.sadf_L_min, L_max=self.sadf_L_max
        )

        self.u_prev = np.zeros(3, dtype=np.float32)
        self.step = 0

        rospy.loginfo("ConsDRED-SMPC ready (mode=%s, in=%s, out=%s, max_vel=%.2f, max_acc=%.2f)",
                      self.output_mode, self.topic_pos_cmd_in, self.topic_pos_cmd_out, self.max_vel, self.max_acc)

    def cb_odom(self, msg: Odometry):
        self.odom = msg

    def cb_pos_cmd(self, msg: PositionCommand):
        self.pos_cmd = msg

    def cb_path(self, msg: Path):
        self.path_ref = msg

    def cb_bspline(self, msg):
        self.bspline_ref = msg  # TODO: optional future parsing

    def _get_reference(self):
        # Prefer PositionCommand as reference (planner output / remapped ref)
        if self.pos_cmd is not None:
            p_ref, v_ref, a_ref, yaw, yaw_dot = poscmd_to_ref_pva(self.pos_cmd)
            return p_ref, v_ref, a_ref, yaw, yaw_dot

        # Fallback: Path
        pv = path_to_ref_pv(self.path_ref)
        if pv is None:
            return None
        p_ref, v_ref = pv
        a_ref = np.zeros(3, dtype=np.float32)
        yaw, yaw_dot = self.yaw_ref, 0.0
        return p_ref, v_ref, a_ref, yaw, yaw_dot

    def _build_obs(self, p, v, q, w, ref, u_prev):
        p_ref, v_ref, a_ref, yaw, yaw_dot = ref
        # x = [p(3), v(3), q(4), w(3)] => 13
        x = np.concatenate([p, v, q, w], axis=0).astype(np.float32)
        r = np.concatenate([p_ref, v_ref, a_ref, np.array([yaw, yaw_dot], dtype=np.float32)], axis=0)
        obs = np.concatenate([x, r, u_prev], axis=0).astype(np.float32)

        # pad/truncate to obs_dim
        if obs.shape[0] < self.obs_dim:
            obs = np.pad(obs, (0, self.obs_dim - obs.shape[0]))
        elif obs.shape[0] > self.obs_dim:
            obs = obs[:self.obs_dim]
        return obs

    def spin(self):
        rate = rospy.Rate(self.control_rate_hz)
        while not rospy.is_shutdown():
            if self.odom is None:
                rate.sleep()
                continue

            ref = self._get_reference()
            if ref is None:
                rate.sleep()
                continue

            p, v, q = odom_to_pvq(self.odom)
            w = odom_to_omega_fallback(self.odom)  # simulation-friendly
            obs = self._build_obs(p, v, q, w, ref, self.u_prev)

            # --- ConsDRED output: disturbance mean (force) w_mean
            explore = self.train_online
            w_mean = self.agent.act(obs, explore=explore).astype(np.float32)  # [fx, fy, fz]
            # debug publish
            self.pub_w_mean.publish(Vector3(float(w_mean[0]), float(w_mean[1]), float(w_mean[2])))
            self.pub_w_std.publish(Vector3(float(self.smpc_w_std[0]), float(self.smpc_w_std[1]), float(self.smpc_w_std[2])))

            # --- compute control via QP (preferred) or fallback
            p_ref, v_ref, a_ref, yaw_ref, yaw_dot = ref

            if self.use_smpc_qp:
                try:
                    a_cmd, info = self.smpc.solve(p, v, p_ref, v_ref, a_ref, w_mean)
                except Exception as e:
                    rospy.logwarn_throttle(1.0, "SMPC QP failed (%s). Falling back to PD.", e)
                    a_cmd = self.simple_tracker.compute_force(p, v, p_ref, v_ref, a_ref, w_mean) / max(self.mass, 1e-6) - np.array([0,0,self.gravity], dtype=np.float32)
            else:
                # PD tracker gives force; convert to acceleration command
                f = self.simple_tracker.compute_force(p, v, p_ref, v_ref, a_ref, w_mean)
                a_cmd = f / max(self.mass, 1e-6) - np.array([0, 0, self.gravity], dtype=np.float32)

            # Clip to max_acc (component-wise)
            a_cmd = np.clip(a_cmd, -self.max_acc, self.max_acc)
            self.u_prev = a_cmd.astype(np.float32)

            # --- output command
            if self.output_mode == "so3":
                # Convert acceleration to force, compensate w_mean: f = m(a + g e3) - w_mean
                f_w = self.mass * (a_cmd + np.array([0.0, 0.0, self.gravity], dtype=np.float32)) - w_mean
                # Optional smoothing
                f_w = try_solve_qp_smoothing(f_w, getattr(self, "_f_prev", f_w), self.qp_u_max)
                self._f_prev = f_w
                so3 = build_so3_command_from_force(f_w, yaw_ref)
                self.pub_cmd.publish(so3)
            else:
                # Publish PositionCommand for px4ctrl. Use p_ref/v_ref as reference, and a_cmd as acceleration.
                pcmd = build_position_command(p_ref, v_ref, a_cmd, yaw_ref, yaw_dot)
                self.pub_cmd.publish(pcmd)

            # --- online training step (very lightweight shaping)
            # reward: - (pos error^2 + 0.1 vel error^2)
            pos_err = p - p_ref
            vel_err = v - v_ref
            reward = - (self.reward_w_pos * float(np.dot(pos_err, pos_err)) + self.reward_w_vel * float(np.dot(vel_err, vel_err)))

            # cost: penalize large estimated disturbance magnitude (proxy for trustworthiness constraint)
            cost = self.cost_w_force * float(np.linalg.norm(w_mean))

            # Next observation: for online training we use the latest state available.
            # If you want strict (s,a,s') tuples, store obs now and fill next_obs on the next cycle.
            next_obs = obs.copy()
            done = False

            if self.train_online:
                self.agent.store(obs, w_mean, reward, cost, next_obs, done)
                logs = self.agent.update(updates=1)
                if logs and (self.step % 200 == 0):
                    rospy.loginfo("RL update: %s", logs)

                if self.checkpoint_every_steps > 0 and (self.step > 0) and (self.step % self.checkpoint_every_steps == 0):
                    os.makedirs(self.checkpoint_dir, exist_ok=True)
                    path = os.path.join(self.checkpoint_dir, f"consdred_step_{self.step}.pt")
                    try:
                        self.agent.save(path)
                        rospy.loginfo("Saved checkpoint: %s", path)
                    except Exception as e:
                        rospy.logwarn("Checkpoint save failed: %s", e)

            self.step += 1
            rate.sleep()


if __name__ == "__main__":
    node = ConsDREDSMPCNode()
    node.spin()
