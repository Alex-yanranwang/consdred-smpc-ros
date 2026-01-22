import numpy as np
from nav_msgs.msg import Odometry, Path


def odom_to_pvq(odom: Odometry):
    p = np.array([odom.pose.pose.position.x,
                  odom.pose.pose.position.y,
                  odom.pose.pose.position.z], dtype=np.float32)
    v = np.array([odom.twist.twist.linear.x,
                  odom.twist.twist.linear.y,
                  odom.twist.twist.linear.z], dtype=np.float32)
    q = np.array([odom.pose.pose.orientation.w,
                  odom.pose.pose.orientation.x,
                  odom.pose.pose.orientation.y,
                  odom.pose.pose.orientation.z], dtype=np.float32)
    return p, v, q


def odom_to_omega_fallback(odom: Odometry):
    # In simulation, IMU is often unavailable; use odom angular velocity.
    w = np.array([odom.twist.twist.angular.x,
                  odom.twist.twist.angular.y,
                  odom.twist.twist.angular.z], dtype=np.float32)
    return w


def path_to_ref_pv(path: Path):
    # Fallback reference: take the first pose in nav_msgs/Path and assume v_ref=0.
    if path is None or len(path.poses) == 0:
        return None
    p_ref = np.array([path.poses[0].pose.position.x,
                      path.poses[0].pose.position.y,
                      path.poses[0].pose.position.z], dtype=np.float32)
    v_ref = np.zeros(3, dtype=np.float32)
    return p_ref, v_ref


def poscmd_to_ref_pva(pos_cmd):
    """Extract reference from quadrotor_msgs/PositionCommand."""
    p_ref = np.array([pos_cmd.position.x, pos_cmd.position.y, pos_cmd.position.z], dtype=np.float32)
    v_ref = np.array([pos_cmd.velocity.x, pos_cmd.velocity.y, pos_cmd.velocity.z], dtype=np.float32)
    a_ref = np.array([pos_cmd.acceleration.x, pos_cmd.acceleration.y, pos_cmd.acceleration.z], dtype=np.float32)
    yaw = float(getattr(pos_cmd, "yaw", 0.0))
    yaw_dot = float(getattr(pos_cmd, "yaw_dot", 0.0))
    return p_ref, v_ref, a_ref, yaw, yaw_dot
