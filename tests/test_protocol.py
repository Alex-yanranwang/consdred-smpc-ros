"""Protocol and numerical checks independent of the published outcome values."""

import itertools

import numpy as np
import pytest
from numpy.testing import assert_allclose

from consdred_smpc_ros.mpc import acados
from consdred_smpc_ros.mpc.flight import axis
from consdred_smpc_ros.mpc.sadf import lag_matrix
from consdred_smpc_ros.physics import MASS, G, Rotors
from consdred_smpc_ros.rl.consdred_agent import Agent, Config
from consdred_smpc_ros.scenario import (
    HORIZON,
    POINTS,
    TIMES,
    WINDS,
    disturbance_zone,
    reference,
)
from consdred_smpc_ros.simulation import GOAL_RADIUS, Simulator
from consdred_smpc_ros.train import sample_winds


def test_waypoints_and_forces():
    assert_allclose(reference(TIMES)[:, :3], POINTS)
    assert_allclose(reference(np.array([0, TIMES[3], 12.5]))[:, 3:], 0, atol=1e-12)
    inside = disturbance_zone(reference(np.arange(1000) / 80)[:, :3])
    assert np.count_nonzero(np.diff(inside)) == 4
    assert_allclose(WINDS, [[0, 3, 0], [-3, 3, 0], [-4, 4, 0]])
    winds = sample_winds(np.random.default_rng(108), 1000)
    assert np.max(np.abs(winds)) <= 3 and np.all(winds[:, 2] == 0)


def test_rotor_dynamics():
    plant = Rotors(1, 1 / 80)
    command = np.array([[MASS * G, 0.0, 0.0, 0.0]])
    assert_allclose(plant.step(command), command, atol=1e-12)
    command[0, 0] += 1
    first = plant.step(command)[0, 0]
    assert MASS * G < first < plant.step(command)[0, 0] < command[0, 0]
    for _ in range(75):
        applied = plant.step(command)
    assert_allclose(applied, command, atol=1e-10)


def test_full_box_check_against_all_vertices():
    n = 6
    qp = axis(2, horizon=n, max_acc=0.8)
    ref = np.tile([1.0, 0.0], (1, n, 1))
    v, m, active = qp.solve(np.zeros((1, 2)), ref, np.zeros((1, n)), details=True)
    assert active[0]
    for signs in itertools.product((-1, 1), repeat=n):
        e = qp.cfg.sigma * np.array(signs)
        inputs = v[0] + lag_matrix(e) @ m[0]
        x = qp.B @ inputs + qp.G @ e
        x[::2] -= 1
        assert np.all(np.abs(np.r_[inputs, x]) <= qp.limits + 2.1e-5)


def test_lookahead_is_used_before_first_move():
    qp = axis(4)
    mean = np.zeros((2, HORIZON))
    mean[1, 5] = 1.0
    command, active = qp.solve(np.zeros((2, 4)), np.zeros((2, HORIZON, 4)), mean)
    assert not active.any()
    assert abs(command[1] - command[0]) > 1e-6


def test_exploration_does_not_mutate_weights():
    agent = Agent(Config(capacity=400), 42)
    obs = np.ones((1, 16), dtype=np.float32)
    mean = agent.act(obs)
    assert mean.shape == (1, 60)
    assert not np.array_equal(mean, agent.act(obs, True))
    assert np.array_equal(mean, agent.act(obs))
    metrics, logs, _ = Simulator().run(WINDS[:1], 3, policy=agent.act, train=agent)
    assert agent.updates == len(logs) == 200 - 128 + 1
    assert metrics["samples"][0] == 200


def test_stop_time_and_measurement_grid():
    record = {}
    metrics, _, history = Simulator().run(WINDS, 7, mode="observer", trace=True, record=record)
    assert metrics["success"][0]
    assert np.linalg.norm(history[-1, 1:4] - POINTS[-1]) <= GOAL_RADIUS
    assert len(history) == metrics["samples"][0] * 5
    assert_allclose(metrics["time_s"][0], history[-1, 0])
    for i, n in enumerate(metrics["samples"]):
        assert_allclose(np.linalg.norm(record["error"][i]) / np.sqrt(n), metrics["rmse"][i])
        assert np.all(record["error"][i, n:] == 0)
        g = record["violations"][i, :n].sum(1)
        assert_allclose(g @ (0.998 ** np.arange(n)), metrics["discounted_constraint"][i])


@pytest.mark.skipif(not acados.enabled(), reason="Optional ACADOS bridge is not configured")
def test_acados_agrees_with_independent_solver(monkeypatch):
    with monkeypatch.context() as local:
        local.delenv("CONSDRED_ACADOS")
        other = axis(2, max_acc=0.8)
    qp = axis(2, max_acc=0.8)
    cases = (
        np.zeros((2, 2)),
        np.repeat([[[0.04, 0.0]], [[1.0, 0.0]]], 20, axis=1),
        np.zeros((2, 20)),
    )
    v, m, active = qp.solve(*cases, details=True)
    expected_v, expected_m, flags = other.solve(*cases, details=True)
    assert active.tolist() == flags.tolist() == [False, True]
    assert_allclose(v, expected_v, atol=3e-5)
    assert_allclose(m, expected_m, atol=3e-5)
