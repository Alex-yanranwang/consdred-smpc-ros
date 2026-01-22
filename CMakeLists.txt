cmake_minimum_required(VERSION 3.0.2)
project(consdred_smpc_ros)

find_package(catkin REQUIRED COMPONENTS
  rospy
  std_msgs
  geometry_msgs
  nav_msgs
  sensor_msgs
  quadrotor_msgs
)

catkin_package()

catkin_install_python(PROGRAMS
  scripts/consdred_smpc_node.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(DIRECTORY src/consdred_smpc_ros/
  DESTINATION ${CATKIN_PACKAGE_PYTHON_DESTINATION}
)
