"""Utilities for ConsDRED-SMPC integration.

Developed by Yanran (Alex) Wang.
"""

import numpy as np

try:
    import cvxpy as cp
    _HAS_CVXPY = True
except Exception:
    cp = None
    _HAS_CVXPY = False


def has_cvxpy() -> bool:
    return _HAS_CVXPY


def sample_w_force_scenarios(w_mean: np.ndarray, w_std: np.ndarray, H: int, n_scen: int, rng: np.random.Generator):
    """Sample external force disturbance scenarios w_k (world frame), shape [n_scen, H, 3]."""
    w_mean = np.asarray(w_mean).reshape(3)
    w_std = np.asarray(w_std).reshape(3)
    out = []
    for _ in range(int(n_scen)):
        eps = rng.normal(0.0, 1.0, size=(H, 3))
        out.append(w_mean[None, :] + eps * w_std[None, :])
    return np.stack(out, axis=0)


class SADFSMPCQP:
    """Scenario-based SADF-SMPC with lower block Toeplitz affine disturbance feedback.

    Dynamics (double integrator, per axis):
        p_{k+1} = p_k + dt * v_k
        v_{k+1} = v_k + dt * (u_k + a_w,k)

    Disturbance:
        w_k: external force (N) in world frame, from ConsDRED.
        a_w,k = w_k / m

    Control parameterization (SADF, lower block Toeplitz):
        u_k = v_nom_k + sum_{j=0..k} M_{k,j} a_w,j
        with Toeplitz structure: M_{k,j} = D_{k-j},  (k>=j)
        and we choose diagonal blocks: D_l = diag(L_l),  L_l in R^3, for lag l=0..H-1.

    This captures the "lower block Toeplitz" structure while keeping the QP tractable.
    You can extend D_l to full 3x3 matrices later.

    Constraints (planner-aligned):
        |v_state| <= max_vel (box, per-axis)
        |u|       <= max_acc (box, per-axis)
        Corridor (polyhedral "safety corridor"):
            p_ref - corridor <= p <= p_ref + corridor    (box per-axis)
    """

    def __init__(self,
                 dt: float,
                 horizon: int,
                 mass: float,
                 max_vel: float,
                 max_acc: float,
                 corridor_xyz: np.ndarray,
                 n_scenarios: int,
                 w_std: np.ndarray,
                 Qp: float,
                 Qv: float,
                 R: float,
                 Ra: float,
                 lags: int,
                 L_min: float,
                 L_max: float,
                 a_nom_max: float = None,
                 seed: int = 0):
        self.dt = float(dt)
        self.H = int(horizon)
        self.m = float(mass)
        self.max_vel = float(max_vel)
        self.max_acc = float(max_acc)
        self.corridor = np.asarray(corridor_xyz, dtype=float).reshape(3)
        self.n_scen = int(n_scenarios)
        self.w_std = np.asarray(w_std, dtype=float).reshape(3)
        self.Qp = float(Qp)
        self.Qv = float(Qv)
        self.R = float(R)
        self.Ra = float(Ra)
        self.lags = int(max(1, min(lags, self.H)))
        self.a_nom_max = float(self.max_acc if a_nom_max is None else a_nom_max)
        self.L_min = float(L_min)
        self.L_max = float(L_max)
        self.rng = np.random.default_rng(int(seed))

    def _build_ref_horizon(self, p0_ref, v0_ref, a0_ref):
        """Build a simple reference rollout for the horizon using constant acceleration a0_ref."""
        p_ref = np.zeros((self.H+1, 3), dtype=float)
        v_ref = np.zeros((self.H+1, 3), dtype=float)
        p_ref[0] = p0_ref
        v_ref[0] = v0_ref
        for k in range(self.H):
            v_ref[k+1] = v_ref[k] + self.dt * a0_ref
            p_ref[k+1] = p_ref[k] + self.dt * v_ref[k]
        return p_ref, v_ref

    def solve(self,
              p0: np.ndarray,
              v0: np.ndarray,
              p_ref0: np.ndarray,
              v_ref0: np.ndarray,
              a_ref0: np.ndarray,
              w_mean: np.ndarray,
              w_std: np.ndarray = None):
        """Solve QP and return the first-step acceleration command u0 (world frame).

        Returns:
            u0: [3]  first step total accel command (excluding gravity)
            info: dict debug fields
        """
        if not _HAS_CVXPY:
            raise RuntimeError("cvxpy is not available; cannot run SADF-SMPC QP")

        p0 = np.asarray(p0).reshape(3)
        v0 = np.asarray(v0).reshape(3)
        p_ref0 = np.asarray(p_ref0).reshape(3)
        v_ref0 = np.asarray(v_ref0).reshape(3)
        a_ref0 = np.asarray(a_ref0).reshape(3)

        p_ref, v_ref = self._build_ref_horizon(p_ref0, v_ref0, a_ref0)

        # sample disturbance scenarios (force) and convert to accel
        w_std = self.w_std if w_std is None else np.asarray(w_std).reshape(3)
        w_s = sample_w_force_scenarios(w_mean, w_std, self.H, self.n_scen, self.rng)  # [S,H,3]
        a_w_s = w_s / self.m  # [S,H,3]

        H = self.H

        # decision vars
        v_nom = cp.Variable((H, 3))      # nominal accel
        L_lag = cp.Variable((self.lags, 3))      # Toeplitz lag vectors L_0..L_{lags-1}

        constraints = []

        # bounds for nominal accel and L
        constraints += [v_nom <= self.a_nom_max, v_nom >= -self.a_nom_max]
        constraints += [L_lag <= self.L_max, L_lag >= self.L_min]

        # build scenario trajectories with affine disturbance feedback
        cost = 0.0

        for s in range(self.n_scen):
            p = [p0]
            v = [v0]

            for k in range(H):
                # u_k = v_nom[k] + sum_{j<=k} diag(L_{k-j}) a_w[j]
                fb = 0
                for j in range(k+1):
                    lag = k - j
                    if lag >= self.lags:
                        continue
                    fb += cp.multiply(L_lag[lag, :], a_w_s[s, j, :])  # elementwise == diag(L)*a_w
                u_k = v_nom[k, :] + fb

                # constraints: accel and vel (planner-like box constraints)
                constraints += [u_k <= self.max_acc, u_k >= -self.max_acc]

                v_next = v[k] + self.dt * (u_k + a_w_s[s, k, :])
                p_next = p[k] + self.dt * v[k]

                constraints += [v_next <= self.max_vel, v_next >= -self.max_vel]

                # corridor constraints around reference
                p_ref_k = p_ref[k+1]
                constraints += [p_next <= p_ref_k + self.corridor,
                                p_next >= p_ref_k - self.corridor]

                # stage cost
                dp = p_next - p_ref_k
                dv = v_next - v_ref[k+1]
                cost += self.Qp * cp.sum_squares(dp) + self.Qv * cp.sum_squares(dv) + self.R * cp.sum_squares(v_nom[k, :])

                p.append(p_next)
                v.append(v_next)

        # regularize L to avoid crazy feedback
        cost += self.Ra * cp.sum_squares(L_lag)

        prob = cp.Problem(cp.Minimize(cost), constraints)
        prob.solve(solver=cp.OSQP, warm_start=True, verbose=False)

        if v_nom.value is None:
            raise RuntimeError("SADF-SMPC QP infeasible or solver failed")

        # compute u0 using first scenario's mean accel (use w_mean as representative)
        a_w0 = np.asarray(w_mean).reshape(3) / self.m
        L0 = np.asarray(L_lag.value[0]).reshape(3)
        u0 = np.asarray(v_nom.value[0]).reshape(3) + L0 * a_w0

        info = {
            "status": prob.status,
            "objective": float(prob.value) if prob.value is not None else None,
            "v0": np.asarray(v_nom.value[0]).reshape(3).tolist(),
            "L0": L0.tolist(),
            "w_mean": np.asarray(w_mean).reshape(3).tolist(),
        }
        return u0, info
