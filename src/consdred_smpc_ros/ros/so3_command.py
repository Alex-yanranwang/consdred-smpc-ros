"""Utilities for ConsDRED-SMPC integration."""

import numpy as np
from quadrotor_msgs.msg import SO3Command


def quat_from_rotmat(R: np.ndarray) -> np.ndarray:
    """Convert rotation matrix to quaternion (x,y,z,w)."""
    # Robust conversion
    m = R
    tr = m[0,0] + m[1,1] + m[2,2]
    if tr > 0:
        S = np.sqrt(tr + 1.0) * 2
        qw = 0.25 * S
        qx = (m[2,1] - m[1,2]) / S
        qy = (m[0,2] - m[2,0]) / S
        qz = (m[1,0] - m[0,1]) / S
    elif (m[0,0] > m[1,1]) and (m[0,0] > m[2,2]):
        S = np.sqrt(1.0 + m[0,0] - m[1,1] - m[2,2]) * 2
        qw = (m[2,1] - m[1,2]) / S
        qx = 0.25 * S
        qy = (m[0,1] + m[1,0]) / S
        qz = (m[0,2] + m[2,0]) / S
    elif m[1,1] > m[2,2]:
        S = np.sqrt(1.0 + m[1,1] - m[0,0] - m[2,2]) * 2
        qw = (m[0,2] - m[2,0]) / S
        qx = (m[0,1] + m[1,0]) / S
        qy = 0.25 * S
        qz = (m[1,2] + m[2,1]) / S
    else:
        S = np.sqrt(1.0 + m[2,2] - m[0,0] - m[1,1]) * 2
        qw = (m[1,0] - m[0,1]) / S
        qx = (m[0,2] + m[2,0]) / S
        qy = (m[1,2] + m[2,1]) / S
        qz = 0.25 * S
    q = np.array([qx, qy, qz, qw], dtype=np.float32)
    q = q / (np.linalg.norm(q) + 1e-9)
    return q


def rotmat_from_force_yaw(f_w: np.ndarray, yaw: float) -> np.ndarray:
    """Construct desired body frame orientation given desired force direction and yaw.

    z_b aligns with force direction.
    """
    z_b = f_w / (np.linalg.norm(f_w) + 1e-9)
    x_c = np.array([np.cos(yaw), np.sin(yaw), 0.0], dtype=np.float32)
    y_b = np.cross(z_b, x_c)
    y_b = y_b / (np.linalg.norm(y_b) + 1e-9)
    x_b = np.cross(y_b, z_b)
    R = np.stack([x_b, y_b, z_b], axis=1)
    return R


def build_so3_command_from_force(f_w: np.ndarray, yaw: float) -> SO3Command:
    """Build quadrotor_msgs/SO3Command message from desired world-frame force and yaw."""
    cmd = SO3Command()
    cmd.force.x = float(f_w[0])
    cmd.force.y = float(f_w[1])
    cmd.force.z = float(f_w[2])

    R = rotmat_from_force_yaw(f_w, yaw)
    q = quat_from_rotmat(R)
    cmd.orientation.x = float(q[0])
    cmd.orientation.y = float(q[1])
    cmd.orientation.z = float(q[2])
    cmd.orientation.w = float(q[3])

    # default gains (can be overridden by downstream or extended)
    cmd.kR[0] = 3.0; cmd.kR[1] = 3.0; cmd.kR[2] = 1.0
    cmd.kOm[0] = 0.2; cmd.kOm[1] = 0.2; cmd.kOm[2] = 0.1
    cmd.aux.enable_motors = True
    cmd.aux.use_external_yaw = False
    cmd.current_yaw = float(yaw)
    return cmd
