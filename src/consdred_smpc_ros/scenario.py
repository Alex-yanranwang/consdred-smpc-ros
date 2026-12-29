"""Seven-waypoint reconstruction from the plan view in Fig. 2."""

import numpy as np
from scipy.interpolate import make_interp_spline

WINDS = np.array([[0.0, 3.0, 0.0], [-3.0, 3.0, 0.0], [-4.0, 4.0, 0.0]])
WORLD = np.array([6.0, 5.5, 2.0])
# Map the visible plot rectangle to the flight envelope in Section VI-A.
# The figure does not give coordinates, altitude or timing.
POINTS = np.array(
    [
        [0.68, 0.72, 1.0],
        [2.25, 2.23, 1.2],
        [3.58, 3.50, 1.35],
        [5.42, 5.27, 1.15],
        [5.39, 4.23, 1.10],
        [4.08, 1.58, 1.30],
        [3.43, 0.34, 1.0],
    ]
)
TIMES = np.array([0.0, 2.3, 3.6, 6.2, 7.8, 9.7, 11.9])
STEPS = 200
RATE = 16
DURATION = STEPS / RATE
HORIZON = 20
PERIOD = 0.05
# Piecewise minimum integrated squared jerk. Stop at the turnaround.
REST = [(1, np.zeros(3)), (2, np.zeros(3))]
LEGS = [
    make_interp_spline(TIMES[s], POINTS[s], k=5, bc_type=(REST, REST))
    for s in (slice(0, 4), slice(3, 7))
]


def reference(t):
    t = np.clip(t, 0.0, TIMES[-1])
    return np.concatenate(
        [np.where((t < TIMES[3])[..., None], LEGS[0](t, i), LEGS[1](t, i)) for i in range(3)],
        axis=-1,
    )


def target(ref):
    x = np.zeros((len(ref), 13))
    x[:, :6] = ref[:, :6]
    x[:, 6] = 1.0
    return x


def violations(x):
    p = x[:, :3]
    bounds = np.any((p < 0) | (p > WORLD), axis=1) | (np.linalg.norm(x[:, 3:6], axis=1) > 12.0)
    left = 1.96 + (3.60 - 1.96) * (p[:, 1] - 1.13) / (3.11 - 1.13)
    unsafe = disturbance_zone(p) & (p[:, 0] > left) & (p[:, 0] < left + 1.28)
    return np.column_stack((bounds, unsafe)).astype(float)


def disturbance_zone(p):
    return (p[:, 1] > 1.13) & (p[:, 1] < 3.11)


class WindObserver:
    """Velocity/thrust innovation as a causal substitute for VID-Fusion."""

    def __init__(self, batch, rng):
        self.rng = rng
        self.gain = rng.uniform(0.55, 0.85, (batch, 1))
        self.estimate = np.zeros((batch, 3))

    def sample(self, delta_v, commanded_delta_v, dt):
        innovation = (delta_v - commanded_delta_v) / dt
        measurement = self.gain * innovation + self.rng.normal(0.0, 0.12, innovation.shape)
        self.estimate += 0.35 * (measurement - self.estimate)
