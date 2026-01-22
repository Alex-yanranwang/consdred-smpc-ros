import numpy as np


class SimpleTracker:
    """Baseline tracker: PD + feedforward accel -> desired force in world frame.

    Inputs:
      p, v: current position/velocity in world frame
      p_ref, v_ref, a_ref: reference from PositionCommand
      w_mean: estimated external force disturbance in world frame

    Output:
      f_W: desired total force in world frame (to be mapped to attitude+thrust).
    """
    def __init__(self, mass: float, gravity: float, kp_pos: float, kd_vel: float, u_max: float = 15.0):
        self.m = float(mass)
        self.g = float(gravity)
        self.kp = float(kp_pos)
        self.kd = float(kd_vel)
        self.u_max = float(u_max)

    def compute_force(self, p, v, p_ref, v_ref, a_ref, w_mean):
        p = np.asarray(p).reshape(3)
        v = np.asarray(v).reshape(3)
        p_ref = np.asarray(p_ref).reshape(3)
        v_ref = np.asarray(v_ref).reshape(3)
        a_ref = np.asarray(a_ref).reshape(3)
        w_mean = np.asarray(w_mean).reshape(3)

        # desired accel: feedforward + PD
        a_des = a_ref + self.kp * (p_ref - p) + self.kd * (v_ref - v)

        # desired force: f = m(a + g e3) - w_hat
        f = self.m * (a_des + np.array([0.0, 0.0, self.g])) - w_mean

        # clip
        n = np.linalg.norm(f)
        if n > self.u_max:
            f = f / (n + 1e-9) * self.u_max
        return f
