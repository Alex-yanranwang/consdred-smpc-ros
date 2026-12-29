"""Utilities for ConsDRED-SMPC integration."""

import numpy as np
import rospy
from quadrotor_msgs.msg import PositionCommand


def build_position_command(
    p_ref: np.ndarray,
    v_ref: np.ndarray,
    a_cmd: np.ndarray,
    yaw: float,
    yaw_dot: float,
    frame_id: str = "world",
) -> PositionCommand:
    """Build quadrotor_msgs/PositionCommand for px4ctrl.

    px4ctrl consumes PositionCommand as reference (pos/vel/acc + yaw).
    We set jerk to zero by default.

    Args:
      p_ref, v_ref: 3D reference position/velocity in world frame
      a_cmd: 3D commanded acceleration in world frame
      yaw, yaw_dot: desired yaw and yaw rate
    """
    msg = PositionCommand()
    msg.header.stamp = rospy.Time.now()
    msg.header.frame_id = frame_id

    msg.position.x, msg.position.y, msg.position.z = (
        float(p_ref[0]),
        float(p_ref[1]),
        float(p_ref[2]),
    )
    msg.velocity.x, msg.velocity.y, msg.velocity.z = (
        float(v_ref[0]),
        float(v_ref[1]),
        float(v_ref[2]),
    )
    msg.acceleration.x, msg.acceleration.y, msg.acceleration.z = (
        float(a_cmd[0]),
        float(a_cmd[1]),
        float(a_cmd[2]),
    )

    # jerk is optional; keep zero
    msg.jerk.x, msg.jerk.y, msg.jerk.z = 0.0, 0.0, 0.0

    msg.trajectory_flag = PositionCommand.TRAJECTORY_STATUS_READY
    msg.trajectory_id = 1
    msg.yaw = float(yaw)
    msg.yaw_dot = float(yaw_dot)
    return msg
