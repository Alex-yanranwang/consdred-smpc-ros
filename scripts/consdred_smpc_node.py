#!/usr/bin/env python3
"""ROS 1 inference only. Train and evaluate independently of the flight loop."""

import os

import numpy as np
import rospy
import torch
from geometry_msgs.msg import Vector3, Vector3Stamped
from nav_msgs.msg import Odometry
from quadrotor_msgs.msg import PositionCommand, SO3Command

from consdred_smpc_ros.mpc.sadf_smpc_qp import SADFSMPCQP, command_force
from consdred_smpc_ros.rl.consdred_agent import load_actor
from consdred_smpc_ros.ros.msg_adapters import (
    odom_to_omega_fallback,
    odom_to_pvq,
    poscmd_to_ref_pva,
)
from consdred_smpc_ros.ros.position_command import build_position_command
from consdred_smpc_ros.ros.so3_command import build_so3_command_from_force


class Node:
    def __init__(self):
        get = rospy.get_param
        self.rate = float(get("~control_rate_hz", 20))
        self.mass = float(get("~mass", 0.98))
        self.gravity = float(get("~gravity", 9.81))
        self.timeout = float(get("~timeout_s", 0.3))
        self.mode = get("~output_mode", "so3")
        if self.mode not in ("so3", "pos_cmd"):
            raise ValueError("unknown output_mode")
        self.wind_source = get("~wind_source", "odometry")
        if self.wind_source not in ("external", "odometry", "none"):
            raise ValueError("unknown wind_source")
        self.mpc = SADFSMPCQP(
            1 / self.rate,
            int(get("~mpc_horizon", 20)),
            self.mass,
            float(get("~max_vel")),
            float(get("~max_acc")),
            get("~corridor_xyz"),
            int(get("~smpc_n_scenarios", 6)),
            get("~smpc_w_std"),
        )
        torch.set_num_threads(1)
        path = os.path.expanduser(get("~checkpoint_path", ""))
        self.actor = load_actor(path) if path else None
        if self.actor is None:
            rospy.logwarn("No checkpoint: observer-only or uncompensated SMPC.")
        self.inputs = {}
        self.last = None
        self.estimate = np.zeros(3)
        self.subscribers = []
        self.listen("odom", "/odom", Odometry)
        if self.wind_source == "external":
            self.listen("wind", "/external_acceleration", Vector3Stamped)
        sim = self.mode == "so3"
        self.listen("ref", "/pos_cmd" if sim else "/pos_cmd_ref", PositionCommand)
        self.publisher = rospy.Publisher(
            "/so3_cmd" if sim else "/position_cmd",
            SO3Command if sim else PositionCommand,
            queue_size=1,
        )
        self.debug = rospy.Publisher("/consdred/debug/w_mean", Vector3, queue_size=1)

    def listen(self, key, topic, kind):
        def receive(msg):
            stamp = msg.header.stamp.to_sec() or rospy.Time.now().to_sec()
            self.inputs[key] = (stamp, msg)

        self.subscribers.append(rospy.Subscriber(topic, kind, receive, queue_size=1))

    def tick(self):
        data = self.inputs.copy()
        now = rospy.Time.now().to_sec()
        if len(data) != len(self.subscribers) or any(
            not 0 <= now - t <= self.timeout for t, _ in data.values()
        ):
            self.last = None
            self.estimate.fill(0.0)
            rospy.logwarn_throttle(2.0, "Waiting for fresh inputs")
            return
        t, odom = data["odom"]
        if self.last is not None and t <= self.last[0]:
            return
        p, v, q = odom_to_pvq(odom)
        rates = odom_to_omega_fallback(odom)
        p_ref, v_ref, a_ref, yaw, yaw_dot = poscmd_to_ref_pva(data["ref"][1])
        if self.wind_source == "external":
            a = data["wind"][1].vector
            self.estimate = np.array([a.x, a.y, a.z])
        elif self.wind_source == "odometry" and self.last is not None:
            stamp, prev_v, prev_a = self.last
            measured = (v - prev_v) / (t - stamp) - prev_a
            self.estimate += 0.35 * (np.clip(measured, -6.0, 6.0) - self.estimate)
        obs = np.r_[p, v, q, rates, self.estimate].astype(np.float32)
        if not np.isfinite(np.r_[obs, p_ref, v_ref, a_ref, yaw, yaw_dot]).all():
            raise ValueError("invalid input")
        residual = (
            self.actor(torch.from_numpy(obs[None, :])).numpy().reshape(-1, 3)
            if self.actor is not None
            else np.zeros((1, 3))
        )
        force_est = self.mass * (self.estimate + residual)
        acc, _ = self.mpc.solve(p, v, p_ref, v_ref, a_ref, force_est)
        if not np.isfinite(acc).all():
            raise ValueError("invalid control")
        msg = (
            build_so3_command_from_force(command_force(acc, self.mass, self.gravity), yaw)
            if self.mode == "so3"
            else build_position_command(p_ref, v_ref, acc, yaw, yaw_dot)
        )
        self.publisher.publish(msg)
        self.debug.publish(Vector3(*map(float, force_est[0])))
        self.last = t, v, acc

    def spin(self):
        rate = rospy.Rate(self.rate)
        while not rospy.is_shutdown():
            try:
                self.tick()
            except (ValueError, RuntimeError) as exc:
                self.last = None
                self.estimate.fill(0.0)
                rospy.logerr_throttle(1.0, "Command withheld: %s", str(exc))
            rate.sleep()


if __name__ == "__main__":
    rospy.init_node("consdred_smpc")
    Node().spin()
