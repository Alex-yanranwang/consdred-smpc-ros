import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from numpy.testing import assert_allclose

from consdred_smpc_ros.evaluate import summarize
from consdred_smpc_ros.mpc.flight import axis
from consdred_smpc_ros.mpc.sadf import lag_matrix, prediction
from consdred_smpc_ros.mpc.sadf_smpc_qp import SADFSMPCQP, command_force
from consdred_smpc_ros.physics import MASS, G, reward, step
from consdred_smpc_ros.rl.consdred_agent import Agent, Config, bellman, load_actor, policy_loss
from consdred_smpc_ros.rl.quantile_loss import quantile_huber_loss
from consdred_smpc_ros.scenario import WINDS, reference, target, violations
from consdred_smpc_ros.simulation import FIELDS, Simulator

ROOT = Path(__file__).resolve().parents[1]


def test_causal_lags():
    changes = np.arange(1.0, 7.0)
    d = lag_matrix(changes)
    assert_allclose(d[:, 0], [0, 1, 2, 3, 4, 5])
    assert_allclose(d[:, 2], [0, 0, 0, 1, 2, 3])
    changes[3:] *= 100
    assert_allclose(lag_matrix(changes)[:4], d[:4])


def test_lifted_prediction():
    f, b, g = prediction(2, 0.05, 20)
    t = np.arange(1, 21) * 0.05
    state = (f @ [1.0, 2.0] + b @ np.ones(20) + g @ np.ones(20)).reshape(-1, 2)
    assert_allclose(state[:, 0], 1 + 2 * t + t**2)
    assert_allclose(state[:, 1], 2 + 2 * t)


def test_joint_qp_bounds_and_shared_first_command():
    qp = axis(2, max_acc=0.8)
    for sign in [1, -1]:
        ref = np.tile([float(sign), 0.0], (1, 20, 1))
        v, m, hit = qp.solve(np.zeros((1, 2)), ref, np.zeros((1, 20)), details=True)
        assert hit[0] and not np.allclose(m[0], qp.m)
        moves = v[0] + qp.D @ m[0]
        assert_allclose(moves[:, 0], sign * 0.8, atol=3e-5)
        assert abs(moves).max() <= 0.80005
        states = (moves @ qp.B.T + qp.E).reshape(-1, 20, 2)
        assert abs(states[:, :, 0] - sign).max() <= qp.cfg.corridor
        assert abs(states[:, :, 1]).max() <= qp.cfg.vel_max


def test_infeasible_qp_is_reported():
    qp = axis(2, corridor=0.01)
    with pytest.raises(RuntimeError, match="infeasible"):
        qp.solve(np.array([[20.0, 0.0]]), np.zeros((1, 20, 2)), np.zeros((1, 20)))


def test_unconstrained_gain_and_cost_gradient():
    qp = axis(4)
    x = np.array([[0.03, 0.02, 0.0, 0.0]])
    ref = np.zeros((1, 20, 4))
    mu = np.full((1, 20), 0.3)
    v, m, hit = qp.solve(x, ref, mu, details=True)
    assert not hit[0]
    # Use both signs. The box solver stores only basis responses.
    sensitivity = np.concatenate([qp.D, -qp.D])
    noise = np.concatenate([qp.E, -qp.E])
    u = v + sensitivity @ m[0]
    grad = u @ qp.H.T + (x @ qp.F.T + mu @ qp.G.T + noise) @ qp.BQ.T
    assert_allclose(grad.mean(0), 0.0, atol=1e-10)
    assert_allclose(np.einsum("sij,si->j", sensitivity, grad), 0.0, atol=1e-10)


def test_outer_loop_compensates_once():
    qp = SADFSMPCQP(0.05, 20, 2.0, 3.0, 6.0, [1.0, 1.0, 1.0], 6, [0.2, 0.2, 0.2])
    acc, info = qp.solve(*([np.zeros(3)] * 5), np.array([2.0, 0.0, 0.0]))
    assert_allclose(acc, info["v0"])
    # Independent finite-horizon least squares at 1 m/s^2 external input.
    b = qp.axes[0].B
    w = np.tile([10.0, 2.0], 20)
    w[-2:] *= 4.0
    design = np.vstack((np.sqrt(w)[:, None] * b, np.sqrt(0.08) * np.eye(20)))
    rhs = np.r_[-np.sqrt(w) * (b @ np.ones(20)), np.zeros(20)]
    assert_allclose(acc[0], np.linalg.lstsq(design, rhs, rcond=None)[0][0])
    assert_allclose(command_force(acc, 2.0, G), [2 * acc[0], 0.0, 2 * G])


def test_hover_and_signed_quaternion_reward():
    x = target(reference(np.array([0.0])))
    u = np.array([[MASS * G, 0.0, 0.0, 0.0]])
    nxt, acc = step(x, u, np.zeros((1, 3)), 1 / 80)
    assert_allclose(nxt, x, atol=1.0e-12)
    assert_allclose(acc, 0.0, atol=1.0e-12)
    nxt[:, 6:10] *= -1
    assert_allclose(reward(nxt, x, u), [-0.000125 * (MASS * G) ** 2])


def test_violation_units():
    x = np.zeros((3, 13))
    x[0, :3] = [2.7, 2.0, 1.0]
    x[1, 3:6] = [9.0, 9.0, 0.0]
    x[2, 0] = 6.001
    assert_allclose(violations(x), [[0, 1], [1, 0], [1, 0]])


def test_quantile_sign_and_terminal():
    loss = quantile_huber_loss(
        torch.tensor([[0.0]]), torch.tensor([[-2.0]]), torch.tensor([0.25])
    )
    assert loss.item() == 1.125
    returns = bellman(torch.ones(2, 3), torch.tensor([[1.0], [0.0]]), torch.ones(2, 3, 4), 0.9)
    assert_allclose(returns[0], 1.0)
    assert_allclose(returns[1], 1.9)


@pytest.mark.parametrize("cost,expected", [(55.0, [-1.0, 0.0, 0.0]), (56.0, [0.0, 1.0, 0.0])])
def test_policy_switch_gradient(cost, expected):
    values = torch.tensor([0.2, cost, 0.4], requires_grad=True)
    loss, _ = policy_loss(values, 50.0, 5.0)
    loss.backward()
    assert_allclose(values.grad, expected)


def test_replay_successors_and_clocks():
    agent = Agent(Config(batch=512, capacity=512), 7)
    sim = Simulator()
    stats, _, trace = sim.run(WINDS[:1], seed=10, policy=agent.act, train=agent, trace=True)
    rows = agent.buffer.data[: agent.buffer.size]
    assert rows.shape == (200, 96) and trace.shape == (1000, len(FIELDS))
    assert not np.array_equal(rows[0, :16], rows[0, 79:95])
    assert_allclose(rows[:-1, 79:95], rows[1:, :16])
    assert rows[:, 95].sum() == 1 and rows[-1, 95] == 1
    assert_allclose(trace[4::5, 7].dot(trace[4::5, 7]) / 200, stats["rmse"] ** 2)
    assert_allclose(trace[0, 15:18], 0.0)
    assert_allclose(trace[0, 18:21], rows[0, 16:19])
    assert_allclose(rows[:, 16:76], agent.act(rows[:, :16]), atol=1e-7)


def test_one_optimizer_step_and_export(tmp_path):
    agent = Agent(Config(batch=4, capacity=8), 0)
    obs = np.ones((4, 16), dtype=np.float32)
    before = agent.act(obs)
    agent.buffer.push(obs, before, np.ones(4), np.ones((4, 2)), obs + 0.1, np.zeros(4))
    assert np.isfinite(agent.update()[1:]).all()
    agent.export(tmp_path / "a.pt", 1)
    assert not np.array_equal(before, agent.act(obs))
    assert_allclose(load_actor(tmp_path / "a.pt")(torch.from_numpy(obs)), agent.act(obs))


def test_packaged_actor_and_reproducible_eval():
    model = ROOT / "models/actor.pt"
    assert (
        hashlib.sha256(model.read_bytes()).hexdigest()
        == json.loads((ROOT / "results/run.json").read_text())["sha256"]
    )
    actor = load_actor(model)
    sim = Simulator()

    def policy(o):
        return actor(torch.from_numpy(o)).numpy()

    a, _, _ = sim.run(WINDS, 401, policy=policy)
    b, _, _ = sim.run(WINDS, 401, policy=policy)
    assert_allclose(a["rmse"], b["rmse"])
    assert (a["rmse"] > 0).all() and (a["rmse"] < 0.5).all()
    a["success"][:] = False
    assert summarize(a)["rmse_success"] is None
