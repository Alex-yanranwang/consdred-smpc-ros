"""Hover-linearized MPC for the 13-state nonlinear test plant."""

import numpy as np

from ..physics import MASS, G, J, to_rotation
from ..scenario import HORIZON, PERIOD
from .sadf import AxisConfig, AxisQP


def axis(
    order, dt=PERIOD, horizon=HORIZON, max_vel=12.0, max_acc=9.0, corridor=3.0, sigma=0.25
):
    lateral = order == 4
    cfg = AxisConfig(
        order,
        (10.0, 2.0, 0.05, 0.002) if lateral else (10.0, 2.0),
        2.0e-5 if lateral else 0.08,
        0.35 * G / J[0] if lateral else max_acc,
        max_acc,
        max_vel,
        corridor,
        sigma,
        horizon,
        dt,
        box=True,
    )
    return AxisQP(cfg)


class FlightController:
    def __init__(self):
        self.xy, self.z = axis(4), axis(2, max_acc=7.0)

    def command(self, x, reference, prediction, pd=False):
        if prediction.shape != (len(x), HORIZON, 3):
            raise ValueError("Expected one disturbance prediction per control interval")
        rot = to_rotation(x[:, 6:10])
        roll, pitch, yaw = rot.as_euler("xyz").T
        rates = x[:, 10:13]
        tilt = G * np.column_stack((pitch, -roll))
        tilt_rate = G * np.column_stack((rates[:, 1], -rates[:, 0]))
        active = np.zeros(len(x), dtype=bool)
        if pd:
            accel = (
                reference[:, 0, 6:9]
                + 6 * (reference[:, 0, :3] - x[:, :3])
                + 4 * (reference[:, 0, 3:6] - x[:, 3:6])
                - prediction[:, 0]
            )
            jerk_dot = 90 * (accel[:, :2] - tilt) - 16 * tilt_rate
            az = np.clip(accel[:, 2], -7.0, 7.0)
        else:
            inputs = []
            for i in range(3):
                state = x[:, [i, i + 3]]
                ref = reference[:, 1:, [i, i + 3]]
                if i < 2:
                    state = np.column_stack((state, tilt[:, i], tilt_rate[:, i]))
                    ref = np.concatenate(
                        (
                            ref,
                            reference[:, 1:, i + 6 : i + 7],
                            np.zeros_like(ref[:, :, :1]),
                        ),
                        axis=2,
                    )
                qp = self.xy if i < 2 else self.z
                mean = prediction[:, :, i]
                u, hit = qp.solve(state, ref, mean)
                inputs.append(u)
                active |= hit
            jerk_dot = np.column_stack(inputs[:2])
            az = inputs[2]
        # Invert the local roll/pitch input transformation and compensate
        # gyroscopic torque. Vertical thrust anticipates current tilt.
        alpha = np.column_stack(
            (-jerk_dot[:, 1] / G, jerk_dot[:, 0] / G, -16 * yaw - 8 * rates[:, 2])
        )
        torque = np.clip(alpha * J + np.cross(rates, J * rates), -0.35, 0.35)
        thrust = np.clip(MASS * (G + az) / np.maximum(0.5, rot.as_matrix()[:, 2, 2]), 0, 22.0)
        return np.column_stack((thrust, torque)), active
