"""One vectorized set of independent rollouts. 80 Hz physics, 20 Hz MPC, 16 Hz RL."""

import numpy as np

from .mpc.flight import FlightController
from .physics import MASS, G, Rotors, observation, reward, step, to_rotation
from .scenario import (
    DURATION,
    HORIZON,
    PERIOD,
    POINTS,
    RATE,
    TIMES,
    WindObserver,
    disturbance_zone,
    reference,
    target,
    violations,
)

TICKS = int(80 * DURATION)
# T in Table II is a training horizon only. Evaluation stops independently per flight.
TIMEOUT = 45.0
GOAL_RADIUS = 0.15
GRID = np.arange(int(TIMEOUT * 80) + 1) / 80
REF = reference(GRID)
HORIZONS = reference(GRID[::4, None] + np.arange(HORIZON + 1) * PERIOD)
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
    "applied_thrust_N",
    "applied_tx_Nm",
    "applied_ty_Nm",
    "applied_tz_Nm",
]


class Simulator:
    def __init__(self, goal_radius=GOAL_RADIUS):
        if not np.isfinite(goal_radius) or goal_radius <= 0:
            raise ValueError("Goal radius must be positive and finite")
        self.goal_radius = goal_radius
        self.ctrl = FlightController()

    def run(
        self,
        winds,
        seed,
        mode="consdred",
        policy=None,
        train=None,
        trace=False,
        record=None,
        *,
        observer=None,
        telemetry=None,
        force_gate=None,
    ):
        if train is not None and len(winds) != 1:
            raise ValueError("Algorithm 2 uses one transition per update")
        rng = np.random.default_rng(seed)
        b = len(winds)
        if mode not in ("consdred", "pd", "smpc", "observer"):
            raise ValueError("unknown controller")
        if observer is None:
            observer = WindObserver(b, rng)
        if telemetry is not None:
            trajectory = []
            first_strike = np.zeros(b, dtype=int)
            actual_dv = np.zeros((b, 3))
        motors = Rotors(b, 1 / 80)
        learning = train is not None
        ticks = TICKS if learning else len(GRID) - 1
        running = np.ones(b, dtype=bool)
        success = np.zeros(b, dtype=bool)
        crashed = np.zeros(b, dtype=bool)
        samples = np.zeros(b, dtype=int)
        discounted = np.zeros((b, 2))
        final = np.zeros(b)
        x = target(np.tile(REF[0], (b, 1)))
        x[:, :3] += rng.normal(0, 0.012, (b, 3))
        x[:, 3:6] += rng.normal(0, 0.018, (b, 3))
        v_old = x[:, 3:6].copy()
        known_dv = np.zeros((b, 3))
        costs = np.zeros((b, 2))
        returns = np.zeros(b)
        errors, counts = [], []
        logs, history = [], []
        hits = np.zeros(b, int)
        peak = np.zeros(b)
        for tick in range(ticks):
            if tick % 5 == 0:
                obs = observation(x, observer.estimate)
                if mode == "consdred":
                    action = policy(obs)
                else:
                    action = np.zeros((b, 3 * HORIZON))
                residual = action.reshape(b, -1, 3)
                pred = np.broadcast_to(residual, (b, HORIZON, 3))
                if mode in ("consdred", "observer"):
                    pred = pred + observer.estimate[:, None, :]
            if tick % 4 == 0:
                ref = np.broadcast_to(HORIZONS[tick // 4], (b, HORIZON + 1, 9))
                cmd, active = self.ctrl.command(x, ref, pred, pd=mode == "pd")
                hits += active & running
            if tick % 5 == 0:
                r = reward(x, target(np.tile(REF[tick], (b, 1))), cmd)
            if force_gate is None:
                external = winds * disturbance_zone(x[:, :3])[:, None]
            else:
                external = winds * force_gate[tick]
            external = external + rng.normal(0, 0.08, (b, 3)) - 0.06 * x[:, 3:6]
            applied = motors.step(cmd)
            # Specific thrust inferred from attitude and collective thrust.
            propulsion = to_rotation(x[:, 6:10]).as_matrix()[:, :, 2] * (applied[:, :1] / MASS)
            propulsion[:, 2] -= G
            known_dv += propulsion / 80
            x, acc = step(x, applied, external, 1 / 80)
            err = np.linalg.norm(x[:, :3] - REF[tick + 1, :3], axis=1)
            peak = np.where(running, np.maximum(peak, err), peak)
            # Ground strike or inversion is the collapse proxy, independent of RMSE.
            crashed |= running & ((x[:, 2] <= 0) | ((x[:, 7:9] ** 2).sum(1) >= 0.5))
            if telemetry is not None:
                actual_dv += external / 80
                first_strike[(first_strike == 0) & crashed] = tick + 1
            if trace and running[0]:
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
                        residual[0, 0],
                        cmd[0],
                        applied[0],
                    ]
                )
            if (tick + 1) % 5 == 0:
                observer.sample(x[:, 3:6] - v_old, known_dv, 1 / 16)
                if telemetry is not None:
                    # The estimate just produced is available only to future control steps.
                    trajectory.append(
                        np.column_stack(
                            (
                                x[:, :3],
                                np.linalg.norm(x[:, 3:6], axis=1),
                                observer.estimate - actual_dv * RATE,
                            )
                        )
                    )
                    actual_dv.fill(0.0)
                v_old = x[:, 3:6].copy()
                known_dv.fill(0.0)
                g = violations(x)
                if record is not None:
                    counts.append((g * running[:, None]).astype(np.uint8))
                costs += g * running[:, None]
                discounted += (0.998 ** (tick // 5)) * g * running[:, None]
                returns += r * running
                errors.append(err * running)
                final[running] = err[running]
                samples += running
                if not learning:
                    if GRID[tick + 1] >= TIMES[-2]:
                        arrived = (
                            np.linalg.norm(x[:, :3] - POINTS[-1], axis=1) <= self.goal_radius
                        )
                        success |= running & arrived & ~crashed
                    running &= ~(success | crashed)
                    if not running.any():
                        break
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
        if record is not None:
            record["error"] = errors.T.copy()
            record["violations"] = np.stack(counts, axis=1)
        if telemetry is not None:
            telemetry["trajectory"] = np.stack(trajectory, axis=1)
            telemetry["strike_tick"] = first_strike
        if not np.isfinite(x).all():
            raise FloatingPointError("nonfinite trajectory")
        if learning:
            success = ~crashed & (final <= self.goal_radius)
        metrics = dict(
            success=success,
            crashed=crashed,
            time_s=samples / RATE,
            samples=samples,
            rmse=np.sqrt((errors**2).sum(0) / samples),
            discounted_constraint=discounted.sum(1),
            discounted_envelope=discounted[:, 0],
            discounted_zone=discounted[:, 1],
            sum_error=errors.sum(0),
            peak_error=peak,
            final_error=final,
            constraint=costs.sum(1),
            envelope=costs[:, 0],
            zone=costs[:, 1],
            reward=returns,
            active_qps=hits,
        )
        return metrics, logs, np.asarray(history)
