"""Rigid body in world-up axes. Quaternions are scalar first, body to world."""

import numpy as np
from scipy.spatial.transform import Rotation

G = 9.81
MASS = 0.98
J = np.array([0.00264, 0.00264, 0.00496])
H1 = np.array([0.025] * 3 + [0.001] * 3 + [0.0025] * 4 + [0.00001] * 3)
H2 = np.full(4, 0.000125)


def to_rotation(q):
    return Rotation.from_quat(q[:, [1, 2, 3, 0]])


def from_rotation(r):
    q = r.as_quat()[:, [3, 0, 1, 2]]
    return np.where(q[:, :1] < 0, -q, q)


def reward(x, target, command):
    # Match quaternion hemispheres before taking the state difference.
    delta = x - target
    flip = (x[:, 6:10] * target[:, 6:10]).sum(1) < 0
    delta[flip, 6:10] = x[flip, 6:10] + target[flip, 6:10]
    return -((delta**2) @ H1 + (command**2) @ H2)


def step(x, command, wind, dt):
    """Midpoint integration of Eq. 1 with zero-order-held thrust and torque."""
    r = to_rotation(x[:, 6:10])
    omega = x[:, 10:]

    def angular(w):
        return (command[:, 1:] - np.cross(w, J * w)) / J

    wm = omega + 0.5 * dt * angular(omega)
    direction = (r * Rotation.from_rotvec(0.5 * dt * wm)).as_matrix()[:, :, 2]
    acc = direction * (command[:, :1] / MASS) + wind
    acc[:, 2] -= G
    return np.column_stack(
        (
            x[:, :3] + dt * x[:, 3:6] + 0.5 * dt**2 * acc,
            x[:, 3:6] + dt * acc,
            from_rotation(r * Rotation.from_rotvec(dt * wm)),
            omega + dt * angular(wm),
        )
    ), acc


def observation(x, measured):
    return np.column_stack((x, measured)).astype(np.float32)


class Rotors:
    """Plus configuration with first-order rotor speed response, in SI units."""

    arm = 0.17
    moment = 0.016
    kf = 8.54858e-6
    mix = np.array(
        [
            [1.0, 1.0, 1.0, 1.0],
            [0.0, arm, 0.0, -arm],
            [-arm, 0.0, arm, 0.0],
            [moment, -moment, moment, -moment],
        ]
    )
    inverse = np.linalg.inv(mix)

    def __init__(self, batch, dt):
        self.speed = np.full((batch, 4), np.sqrt(MASS * G / (4 * self.kf)))
        self.up, self.down = np.exp(-0.5 * dt / np.array([0.0125, 0.025]))

    def step(self, command):
        target_speed = np.sqrt(np.maximum(0.0, command @ self.inverse.T) / self.kf).clip(
            max=838.0
        )
        decay = np.where(target_speed > self.speed, self.up, self.down)
        mid = target_speed + (self.speed - target_speed) * decay
        self.speed = target_speed + (mid - target_speed) * decay
        return (self.kf * mid**2) @ self.mix.T
