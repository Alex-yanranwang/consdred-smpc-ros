"""Outer-loop controller for downstream SO3Command / px4ctrl attitude loops."""

import numpy as np

from .sadf import AxisConfig, AxisQP


class SADFSMPCQP:
    """Constrained translational model. Acceleration commands exclude gravity."""

    def __init__(
        self,
        dt,
        horizon,
        mass,
        max_vel,
        max_acc,
        corridor_xyz,
        n_scenarios,
        w_std,
        Qp=10.0,
        Qv=2.0,
        R=0.08,
        seed=2024,
    ):
        self.dt, self.H, self.mass = dt, horizon, mass
        if min(dt, mass, max_acc, max_vel, *corridor_xyz, *w_std) <= 0 or n_scenarios % 2:
            raise ValueError("positive limits and an even scenario count required")
        self.axes = [
            AxisQP(
                AxisConfig(
                    2,
                    (Qp, Qv),
                    R,
                    max_acc,
                    max_acc,
                    max_vel,
                    corridor_xyz[i],
                    w_std[i] / mass,
                    horizon,
                    dt,
                    n_scenarios // 2,
                    seed + i,
                )
            )
            for i in range(3)
        ]

    def solve(self, p0, v0, p_ref0, v_ref0, a_ref0, w_mean):
        """Inputs in world axes. w_mean is force (N), not acceleration."""
        t = np.arange(1, self.H + 1)[:, None] * self.dt
        ref = np.stack(
            (p_ref0 + t * v_ref0 + 0.5 * t * t * a_ref0, v_ref0 + t * a_ref0), axis=-1
        )
        w = np.broadcast_to(np.asarray(w_mean), (self.H, 3))
        u = np.zeros(3)
        active = []
        for i, qp in enumerate(self.axes):
            state = np.array([[p0[i], v0[i]]])
            mean = w[None, :, i] / self.mass
            value, hit = qp.solve(state, ref[None, :, i, :], mean)
            u[i] = value[0]
            active.append(bool(hit[0]))
        return u, dict(active=active, status="solved", v0=u.tolist())


def command_force(acceleration, mass, gravity):
    """The MPC command already accounts for external acceleration."""
    return mass * (np.asarray(acceleration) + np.array([0.0, 0.0, gravity]))
