"""SO3Command convention used by A-Framework's quadrotor_simulator_so3."""

import numpy as np
import rospy
from quadrotor_msgs.msg import SO3Command
from scipy.spatial.transform import Rotation


def rotmat_from_force_yaw(force, yaw):
    norm = np.linalg.norm(force)
    if not np.isfinite(norm) or norm < 1e-8:
        raise ValueError("invalid thrust")
    z = force / norm
    y = np.cross(z, [np.cos(yaw), np.sin(yaw), 0.0])
    if np.linalg.norm(y) < 1e-7:
        y = np.cross(z, [0.0, 0.0, 1.0])
    y /= np.linalg.norm(y)
    return np.column_stack((np.cross(y, z), y, z))


def build_so3_command_from_force(f_w, yaw):
    cmd = SO3Command()
    cmd.header.stamp = rospy.Time.now()
    cmd.header.frame_id = "world"
    cmd.force.x, cmd.force.y, cmd.force.z = map(float, f_w)
    q = Rotation.from_matrix(rotmat_from_force_yaw(f_w, yaw)).as_quat()
    cmd.orientation.x, cmd.orientation.y, cmd.orientation.z, cmd.orientation.w = map(float, q)
    cmd.kR = [1.0, 1.0, 1.0]
    cmd.kOm = [0.07, 0.07, 0.1]
    cmd.aux.enable_motors = True
    cmd.aux.use_external_yaw = False
    cmd.aux.current_yaw = float(yaw)
    return cmd
