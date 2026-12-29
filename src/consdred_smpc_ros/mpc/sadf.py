"""Simplified Affine Disturbance Feedback (SADF) for one linearized axis (Eqs. 2, 9-11)."""

from dataclasses import dataclass

import numpy as np
import osqp
from scipy import sparse
from scipy.linalg import block_diag, expm, toeplitz
from scipy.optimize import LinearConstraint, linprog, minimize


def lag_matrix(noise):
    """Map [M_1,...,M_(N-1)] to M epsilon. Row zero is identically zero."""
    return toeplitz(np.r_[0.0, noise[:-1]], np.zeros(len(noise) - 1))


def prediction(order, dt, horizon):
    # Horizontal [p, v, g*tilt, g*tilt_rate], vertical [p, v].
    # ZOH on both the last derivative (control) and external acceleration.
    aug = np.zeros((order + 2, order + 2))
    aug[:order, :order] = np.eye(order, k=1)
    aug[order - 1, order] = aug[1, order + 1] = 1.0
    disc = expm(aug * dt)
    a, b, g = np.split(disc[:order], [order, order + 1], axis=1)
    f = np.vstack([np.linalg.matrix_power(a, k) for k in range(horizon + 1)])

    def lift(col):
        impulse = (f[:-order] @ col).ravel()
        return np.column_stack(
            [
                np.r_[np.zeros(k * order), impulse[: (horizon - k) * order]]
                for k in range(horizon)
            ]
        )

    return f[order:], lift(b), lift(g)


@dataclass(frozen=True)
class AxisConfig:
    order: int
    weights: tuple
    effort: float
    input_max: float
    accel_max: float
    vel_max: float
    corridor: float
    sigma: float
    horizon: int = 20
    dt: float = 0.05
    scenario_pairs: int = 3
    seed: int = 2024


class AxisQP:
    """Exact condensed quadratic cost for fixed paired scenarios.

    Use innovations e = w - mean. Free v absorbs M*mean. The scenario
    distribution is symmetric, hence nominal and feedback Hessian blocks
    separate. We solve BOTH blocks jointly whenever a constraint binds.
    """

    def __init__(self, cfg):
        self.cfg = cfg
        n, d = cfg.horizon, cfg.order
        if n < 2 or d not in (2, 4) or cfg.scenario_pairs < 1 or cfg.sigma <= 0:
            raise ValueError("invalid horizon, state order or uncertainty")
        self.F, self.B, self.G = prediction(d, cfg.dt, n)
        q = np.tile(cfg.weights, n).astype(float)
        q[-d:] *= 4
        self.BQ = self.B.T * q
        self.H = self.BQ @ self.B + cfg.effort * np.eye(n)
        rng = np.random.default_rng(cfg.seed)
        draws = rng.choice([-1.0, 1.0], size=(cfg.scenario_pairs, n)) * cfg.sigma
        # Both signs enforce the same first move. Include a nominal scenario
        # in the constraints implicitly by convexity.
        self.eps = np.vstack((draws, -draws))
        self.D = np.stack([lag_matrix(e) for e in self.eps])
        self.E = self.eps @ self.G.T
        hm = np.mean(self.D.transpose(0, 2, 1) @ self.H @ self.D, axis=0)
        self.fm = np.einsum("ski,sk->i", self.D, self.E @ self.BQ.T) / len(self.eps)
        self.m = -np.linalg.solve(hm, self.fm)
        self.K = -np.linalg.solve(self.H, self.BQ)
        # Bounds on inputs and predicted states, including terminal tube.
        boxes = [cfg.corridor, cfg.vel_max] + ([cfg.accel_max] if d == 4 else [])
        self.sel = np.array([k * d + i for k in range(n) for i in range(len(boxes))])
        self.limits = np.r_[np.full(n, cfg.input_max), np.tile(boxes, n)].astype(float)
        self.limits[-len(boxes)] *= 0.8
        self.C = np.vstack((np.eye(n), self.B[self.sel]))
        self.off = np.column_stack((np.zeros_like(self.eps), self.E[:, self.sel]))
        self.feedback = self.C @ self.D
        self.margin = np.max(self.feedback @ self.m + self.off, axis=0)
        # Whiten about the unconstrained solution z*. In coordinates
        # z=z*+W y, the remaining objective is ||y||^2/2. This avoids
        # poorly scaled torque / position rows in the fourth-order model.
        hessian = block_diag(self.H, hm)
        self.W = np.linalg.solve(np.linalg.cholesky(hessian).T, np.eye(2 * n - 1))
        self.A = np.vstack([np.column_stack((self.C, h)) for h in self.feedback])
        transformed = self.A @ self.W
        self.scale = np.linalg.norm(transformed, axis=1)
        self.normals = transformed / self.scale[:, None]

    def _constrained(self, z, lo, hi):
        # Constraint generation. If the optimizer over a subset satisfies
        # every omitted bound, it is also optimal for the full problem.
        lower, upper = (lo - self.A @ z) / self.scale, (hi - self.A @ z) / self.scale
        rows = []
        y = np.zeros_like(z)
        for _ in range(len(lo) + 1):
            value = self.normals @ y
            gap = np.maximum(lower - value, value - upper)
            if (gap * self.scale).max() <= 2.0e-5:
                return z + self.W @ y
            worst = int(np.argmax(gap * self.scale))
            if worst in rows:
                raise RuntimeError("residual exceeds QP tolerance")
            rows.append(worst)
            solver = osqp.OSQP()
            solver.setup(
                P=sparse.eye(len(z), format="csc"),
                q=np.zeros_like(z),
                A=sparse.csc_matrix(self.normals[rows]),
                l=lower[rows],
                u=upper[rows],
                verbose=False,
                eps_abs=1e-8,
                eps_rel=1e-8,
                max_iter=2500,
            )
            result = solver.solve()
            if result.info.status == "solved":
                y = result.x
            elif "infeasible" in result.info.status:
                raise RuntimeError(f"axis {self.cfg.order}: {result.info.status}")
            else:
                # Near-parallel scenario planes can stall ADMM. Solve the
                # identical projection with a dense active-set method.
                bounds = LinearConstraint(self.normals[rows], lower[rows], upper[rows])
                dense = minimize(
                    lambda a: 0.5 * (a @ a),
                    y,
                    jac=lambda a: a,
                    constraints=[bounds],
                    method="SLSQP",
                    options={"ftol": 1e-11, "maxiter": 300},
                )
                if not dense.success:
                    feasibility = linprog(
                        np.zeros_like(y),
                        A_ub=np.vstack((self.normals, -self.normals)),
                        b_ub=np.r_[upper, -lower],
                        bounds=(None, None),
                        method="highs",
                    )
                    if feasibility.status == 2:
                        raise RuntimeError("SADF constraints infeasible")
                    raise RuntimeError(f"QP failed: {result.info.status}, {dense.message}")
                y = dense.x
        raise RuntimeError("QP did not converge")

    def solve(self, state, ref, mean, details=False):
        """Batched states (b,d), targets (b,N,d), mean (b,N), return u0."""
        n = self.cfg.horizon
        free = state @ self.F.T + mean @ self.G.T
        err = free - ref.reshape(len(state), -1)
        v = err @ self.K.T
        # Corridor applies to position error, other limits to absolute states.
        base = free[:, self.sel].copy()
        pos = self.sel % self.cfg.order == 0
        base[:, pos] = err[:, self.sel[pos]]
        shift = np.column_stack((np.zeros_like(v), base))
        active = np.any(np.abs(v @ self.C.T + shift) + self.margin > self.limits + 1e-9, axis=1)
        m = np.tile(self.m, (len(state), 1)) if details else None
        for i in np.flatnonzero(active):
            offset = shift[i] + self.off
            lo, hi = (-self.limits - offset).ravel(), (self.limits - offset).ravel()
            solution = self._constrained(np.r_[v[i], self.m], lo, hi)
            v[i] = solution[:n]
            if details:
                m[i] = solution[n:]
        if details:
            return v, m, active
        return v[:, 0], active
