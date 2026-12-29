"""One vectorized set of independent rollouts. 80 Hz physics, 20 Hz MPC, 16 Hz RL."""

import numpy as np

from .mpc.flight import FlightController
from .physics import MASS, G, observation, reward, step, to_rotation
from .scenario import (
    DURATION,
    WindObserver,
    disturbance_zone,
    reference,
    target,
    violations,
)

TICKS = int(80 * DURATION)
GRID = np.arange(TICKS + 1) / 80
REF = reference(GRID)
HORIZONS = reference(GRID[::4, None] + np.arange(21) * 0.05)
FIELDS = [
    "time_s",
    "x",
    "y",
    "z",
    "ref_x",
    "ref_y",
    "ref_z",
    "error_m",
    "speed_mps",
    "ax",
    "ay",
    "az",
    "external_x",
    "external_y",
    "external_z",
    "measured_x",
    "measured_y",
    "measured_z",
    "residual_x",
    "residual_y",
    "residual_z",
    "thrust_N",
    "tx_Nm",
    "ty_Nm",
    "tz_Nm",
]


class Simulator:
    def __init__(self):
        self.ctrl = FlightController()

    def run(self, winds, seed, mode="consdred", policy=None, train=None, trace=False):
        rng = np.random.default_rng(seed)
        b = len(winds)
        observer = WindObserver(b, rng)
        x = target(np.tile(REF[0], (b, 1)))
        x[:, :3] += rng.normal(0, 0.012, (b, 3))
        x[:, 3:6] += rng.normal(0, 0.018, (b, 3))
        v_old = x[:, 3:6].copy()
        known_dv = np.zeros((b, 3))
        costs = np.zeros((b, 2))
        returns = np.zeros(b)
        errors = []
        logs, history = [], []
        hits = np.zeros(b, int)
        peak = np.zeros(b)
        min_height = x[:, 2].copy()
        for tick in range(TICKS):
            if tick % 5 == 0:
                obs = observation(x, observer.estimate)
                if mode == "consdred":
                    action = policy(obs)
                else:
                    action = np.zeros_like(observer.estimate)
                # Freeze prediction until the next estimator update.
                pred = (
                    observer.estimate + action if mode in ("consdred", "observer") else action
                )
            if tick % 4 == 0:
                ref = np.broadcast_to(HORIZONS[tick // 4], (b, 21, 9))
                cmd, active = self.ctrl.command(x, ref, pred, pd=mode == "pd")
                hits += active
            if tick % 5 == 0:
                r = reward(x, target(np.tile(REF[tick], (b, 1))), cmd)
            external = winds * disturbance_zone(x[:, :3])[:, None]
            external = external + rng.normal(0, 0.08, (b, 3)) - 0.06 * x[:, 3:6]
            # Specific thrust inferred from attitude and collective thrust.
            propulsion = to_rotation(x[:, 6:10]).as_matrix()[:, :, 2] * (cmd[:, :1] / MASS)
            propulsion[:, 2] -= G
            known_dv += propulsion / 80
            x, acc = step(x, cmd, external, 1 / 80)
            err = np.linalg.norm(x[:, :3] - REF[tick + 1, :3], axis=1)
            peak = np.maximum(peak, err)
            min_height = np.minimum(min_height, x[:, 2])
            if trace:
                history.append(
                    np.r_[
                        GRID[tick + 1],
                        x[0, :3],
                        REF[tick + 1, :3],
                        err[0],
                        np.linalg.norm(x[0, 3:6]),
                        acc[0],
                        external[0],
                        observer.estimate[0],
                        action[0],
                        cmd[0],
                    ]
                )
            if (tick + 1) % 5 == 0:
                observer.sample(x[:, 3:6] - v_old, known_dv, 1 / 16)
                v_old = x[:, 3:6].copy()
                known_dv.fill(0.0)
                g = violations(x)
                costs += g
                returns += r
                errors.append(err)
                if train is not None:
                    train.buffer.push(
                        obs,
                        action,
                        r,
                        g,
                        observation(x, observer.estimate),
                        np.full(b, tick + 1 == TICKS),
                    )
                    result = train.update()
                    if result is not None:
                        logs.append(result)
        errors = np.stack(errors)
        if not np.isfinite(x).all():
            raise FloatingPointError("nonfinite trajectory")
        success = (min_height > 0) & (peak < 2.0) & (errors[-1] < 0.3)
        metrics = dict(
            success=success,
            rmse=np.sqrt((errors**2).mean(0)),
            sum_error=errors.sum(0),
            peak_error=peak,
            final_error=errors[-1],
            constraint=costs.sum(1),
            envelope=costs[:, 0],
            zone=costs[:, 1],
            reward=returns,
            active_qps=hits,
        )
        return metrics, logs, np.asarray(history)
