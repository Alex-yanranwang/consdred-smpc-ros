"""Message-level tests, no ROS master or hardware."""

import runpy
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace as Msg

import numpy as np
import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]


class Vec(Msg):
    def __init__(self, x=0.0, y=0.0, z=0.0):
        super().__init__(x=x, y=y, z=z)


class Position(Msg):
    TRAJECTORY_STATUS_READY = 1

    def __init__(self):
        super().__init__(
            header=Msg(), position=Vec(), velocity=Vec(), acceleration=Vec(), jerk=Vec()
        )


class SO3:
    __slots__ = ("header", "orientation", "force", "kR", "kOm", "aux")

    def __init__(self):
        self.header, self.orientation, self.force, self.aux = Msg(), Msg(), Vec(), Msg()


def test_launch_install():
    cmake = (ROOT / "CMakeLists.txt").read_text()
    assert "catkin_python_setup()" in cmake
    for path in (ROOT / "launch").glob("*.launch"):
        tree = ET.parse(path)
        for node in tree.findall("node"):
            if node.attrib["pkg"] == "consdred_smpc_ros":
                script = node.attrib["type"]
                assert (ROOT / "scripts" / script).is_file() and script in cmake
        for param in tree.iter("rosparam"):
            assert (ROOT / "configs" / Path(param.attrib["file"]).name).is_file()


@pytest.mark.parametrize("profile", ["sim", "exp"])
@pytest.mark.parametrize("use_actor", [False, True])
def test_no_publishing_stale_data(monkeypatch, profile, use_actor):
    config = yaml.safe_load((ROOT / f"configs/consdred_smpc_{profile}.yaml").read_text())
    config["checkpoint_path"] = str(ROOT / "models/actor.pt")
    t = [1.0]
    stamp = Msg(to_sec=lambda: t[0])
    messages = {}
    subs = {}

    def subscribe(topic, kind, receive, queue_size):
        subs[topic] = receive
        return receive

    def publish(topic, kind, queue_size):
        messages[topic] = []
        return Msg(publish=messages[topic].append)

    modules = {
        "rospy": Msg(
            get_param=lambda k, d=None: config.get(k[1:], d),
            Subscriber=subscribe,
            Publisher=publish,
            Time=Msg(now=lambda: stamp),
            logwarn_throttle=lambda *args: None,
        ),
        "geometry_msgs.msg": Msg(Vector3=Vec, Vector3Stamped=Msg),
        "nav_msgs.msg": Msg(Odometry=Msg),
        "quadrotor_msgs.msg": Msg(PositionCommand=Position, SO3Command=SO3),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    for adapter in ("so3_command", "position_command", "msg_adapters"):
        monkeypatch.delitem(sys.modules, "consdred_smpc_ros.ros." + adapter, raising=False)
    node = runpy.run_path(str(ROOT / "scripts/consdred_smpc_node.py"))["Node"]()
    if not use_actor:
        node.actor = None
    header = Msg(stamp=stamp)
    odom = Msg(
        header=header,
        pose=Msg(pose=Msg(position=Vec(), orientation=Msg(w=1, x=0, y=0, z=0))),
        twist=Msg(twist=Msg(linear=Vec(), angular=Vec())),
    )
    odom.pose.pose.position.z = 1.0
    pos = Position()
    pos.header = header
    pos.position.z = 1.0
    pos.yaw = 0.2
    subs["/odom"](odom)
    sim = profile == "sim"
    out = messages["/so3_cmd" if sim else "/position_cmd"]
    subs["/pos_cmd" if sim else "/pos_cmd_ref"](pos)
    if not sim:
        node.tick()
        assert not out
        subs["/external_acceleration"](Msg(header=header, vector=Vec(0.1, 0, 0)))
    node.tick()
    node.tick()
    assert len(out) == 1
    wind = np.array([0.0 if sim else 0.1, 0.0, 0.0])
    p = np.array([0.0, 0.0, 1.0])
    zeros = np.zeros(3)
    obs = np.r_[p, zeros, 1.0, zeros, zeros, wind].astype(np.float32)
    residual = (
        node.actor(torch.from_numpy(obs[None])).numpy().reshape(20, 3)
        if use_actor
        else np.zeros((20, 3))
    )
    force = node.mass * (wind + residual)
    expected, _ = node.mpc.solve(p, zeros, p, zeros, zeros, force)
    debug = messages["/consdred/debug/w_mean"][0]
    np.testing.assert_allclose([debug.x, debug.y, debug.z], force[0])
    if sim:
        assert out[0].aux.current_yaw == pytest.approx(0.2)
        assert out[0].force.z == pytest.approx(0.98 * (9.81 + expected[2]))
        if not use_actor:
            assert out[0].force.z == pytest.approx(0.98 * 9.81)
    else:
        assert out[0].acceleration.x == pytest.approx(expected[0])
        if not use_actor:
            assert out[0].acceleration.x < 0
    t[0] = 2.0
    subs["/odom"](odom)
    node.tick()
    assert len(out) == 1 and node.last is None
