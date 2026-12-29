#!/usr/bin/env python3
"""Drive only the simulator. Disturbance truth goes exclusively to the plant."""

import numpy as np
import rospy
from geometry_msgs.msg import Vector3
from nav_msgs.msg import Odometry
from quadrotor_msgs.msg import PositionCommand, SO3Command

from consdred_smpc_ros.physics import MASS
from consdred_smpc_ros.ros.position_command import build_position_command
from consdred_smpc_ros.scenario import DURATION, WINDS, disturbance_zone, reference


def main():
    rospy.init_node("consdred_reference")
    case = int(rospy.get_param("~case", 1))
    if case not in (1, 2, 3):
        raise ValueError("case must be 1, 2 or 3")
    pub = rospy.Publisher("~reference", PositionCommand, queue_size=1)
    wind = rospy.Publisher("~force", Vector3, queue_size=1)
    state = {}

    def odom(msg):
        state["p"] = msg.pose.pose.position

    def started(_):
        state.setdefault("start", rospy.Time.now().to_sec() + 2.0)

    rospy.Subscriber("~odom", Odometry, odom, queue_size=1)
    rospy.Subscriber("~cmd", SO3Command, started, queue_size=1)
    rate = rospy.Rate(50.0)
    while not rospy.is_shutdown():
        now = rospy.Time.now().to_sec()
        t = now - state.get("start", now)
        p, v, a = np.split(reference(max(t, 0.0)), 3)
        if t <= 0:
            a.fill(0)
        pub.publish(build_position_command(p, v, a, 0.0, 0.0))
        point = state.get("p")
        on = (
            point is not None
            and 0 < t < DURATION
            and disturbance_zone(np.array([[point.x, point.y, point.z]]))[0]
        )
        wind.publish(Vector3(*map(float, MASS * WINDS[case - 1] * on)))
        rate.sleep()


if __name__ == "__main__":
    main()
