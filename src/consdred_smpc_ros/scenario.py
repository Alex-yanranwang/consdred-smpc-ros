"""Reconstruction of Fig. 2 with assumed waypoints and a simulated wind estimator."""

import numpy as np
from scipy.interpolate import CubicSpline

WINDS = np.array([[0.0, 3.0, 0.0], [-3.0, 3.0, 0.0], [-4.0, 4.0, 0.0]])
POINTS = np.array(
    [
        [0.5, 0.4, 1.0],
        [2.0, 1.9, 1.2],
        [3.5, 3.4, 1.35],
        [5.35, 5.0, 1.15],
        [5.2, 3.9, 1.1],
        [4.2, 2.1, 1.3],
        [3.3, 0.45, 1.0],
    ]
)
WORLD = np.array([6.0, 5.5, 2.0])
DURATION = 12.5
# Last 0.6 s for settling.
SPLINE = CubicSpline([0.0, 2.45, 4.15, 6.35, 8.0, 9.55, 11.9], POINTS, bc_type="clamped")


def reference(t):
    t = np.asarray(t)
    s = np.minimum(t, SPLINE.x[-1])
    moving = (t <= SPLINE.x[-1])[..., None]
    return np.concatenate((SPLINE(s), SPLINE(s, 1) * moving, SPLINE(s, 2) * moving), axis=-1)


def target(ref):
    x = np.zeros((len(ref), 13))
    x[:, :6] = ref[:, :6]
    x[:, 6] = 1.0
    return x


def violations(x):
    p = x[:, :3]
    bounds = np.any((p < 0) | (p > WORLD), axis=1) | (np.linalg.norm(x[:, 3:6], axis=1) > 12.0)
    # Parallelogram between the two legs of the route, extruded vertically.
    unsafe = (
        (p[:, 1] > 1.25)
        & (p[:, 1] < 3.25)
        & (p[:, 0] - p[:, 1] > 0.38)
        & (p[:, 0] - p[:, 1] < 1.4)
    )
    return np.column_stack((bounds, unsafe)).astype(float)


def disturbance_zone(p):
    return (p[:, 1] > 1.25) & (p[:, 1] < 3.25)


class WindObserver:
    """Wind estimator using velocity and thrust measurements as a proxy for VID-Fusion.

    Only completed intervals of velocity and known propulsive acceleration
    are inputs. No simulator disturbance, map or future data are passed in.
    """

    def __init__(self, batch, rng):
        self.rng = rng
        self.gain = rng.uniform(0.55, 0.85, (batch, 1))
        self.estimate = np.zeros((batch, 3))

    def sample(self, delta_v, commanded_delta_v, dt):
        innovation = (delta_v - commanded_delta_v) / dt
        measurement = self.gain * innovation + self.rng.normal(0.0, 0.12, innovation.shape)
        self.estimate += 0.35 * (measurement - self.estimate)
