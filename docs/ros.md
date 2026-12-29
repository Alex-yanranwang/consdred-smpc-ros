# ROS 1 集成说明

本次在 macOS 上完成独立训练和仿真，核对了 A-Framework 的 SO3Command、AuxCommand、PositionCommand 消息和模拟器源码，并以消息替身测试两种输出及输入过期行为。没有在 ROS Noetic、Gazebo、PX4 或真机上运行。这里的启动文件用于后续集成测试。

## 在已有 A-Framework 工作空间构建

将本包整个目录放入 [A-Framework-for-Robot-Autonomy](https://github.com/Alex-yanranwang/A-Framework-for-Robot-Autonomy) 的 src，确认工作空间中只有一个同名包。以下命令从工作空间根目录执行，所用 Python 要能同时导入 rospy 和 torch。

```bash
source /opt/ros/noetic/setup.bash
python3 -m pip install -r src/consdred_smpc_ros/requirements.txt
catkin_make
source devel/setup.bash
roslaunch consdred_smpc_ros physics_demo.launch case:=1
```

case 可取 1、2、3。该启动文件依赖 A-Framework 的 so3_quadrotor_simulator 和 quadrotor_msgs。它单独启动动力学模拟器、参考轨迹及风扰发布器和本控制节点。收到第一条控制消息后先悬停 2 s，再走重建航点，结束后持续发布终点参考。程序化风扰只发往模拟器的 force_disturbance 输入，单位 N。这里不含独立仿真的额外噪声和阻力模型，模拟器使用自身的动力学，不能直接套用 results 的实测数字。

本机 A-Framework 快照中 planner/plan_manage/launch/simulator.xml 默认启用 poscmd_2_odom，物理模拟器和原 SO3 控制节点在注释块内。不要将该里程计直通节点与物理仿真同时启动。使用自己的规划器时单独加载 consdred_smpc_framework.launch，并检查 SO3 指令和里程计各自只有一个发布者。

## 输入和输出

| 信号 | 约定 |
|---|---|
| /odom | nav_msgs/Odometry，位置、线速度为世界系，角速度为机体系。与 A-Framework 模拟器一致，其他里程计源应先确认速度坐标系 |
| /pos_cmd 或 /pos_cmd_ref | quadrotor_msgs/PositionCommand，含世界系位置、速度、加速度和偏航角、角速度 |
| /external_acceleration | wind_source 为 external 时必需，geometry_msgs/Vector3Stamped，世界系 m/s²。需要把 VID-Fusion 输出转换为这种约定 |
| /consdred/debug/w_mean | 预测总外力，世界系 N |
| /so3_cmd | 模拟器 SO3Command。世界系合力取 m 乘以指令加速度与重力补偿之和 |
| /position_cmd | PositionCommand 接口，默认重映射到 /consdred/replay/position_cmd，仅用于记录回放 |

ROS 外环把姿态和推力控制交给下游，优化三轴平移双积分模型，使用当前规划指令的常加速度外推。节点在 20 Hz 调用推理，与独立实验中的 16 Hz 学习时钟不同。odometry 模式用已完成周期的速度差和上一指令估计外加速度。未提供外部风信号时也可选 none。指定权重不存在或不兼容将报错，显式空路径会停用网络。旧 27 维权重不兼容新 16 维观测。

原来的在线探索、复制经验、PD 静默降级和取 Path 首点的参考回退已移除。只接受 PositionCommand 参考。输入过期、无解或数值错误时节点不发布本次指令。下游可能继续保持上一指令，停止发布本身不构成飞行保护。实飞接口名称沿用原仓，默认隔离于 px4ctrl。未经整机标定、时延和故障保护验证，不应用本次仿真权重控制真机。
