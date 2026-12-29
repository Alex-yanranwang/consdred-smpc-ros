"""Simplified Affine Disturbance Feedback (SADF) for one linearized axis (Eqs. 2, 9-11)."""

from dataclasses import dataclass

import numpy as np
import osqp
from scipy import sparse
from scipy.linalg import block_diag, expm, toeplitz
from scipy.optimize import LinearConstraint, linprog, minimize

from . import acados


def project(normals, lower, upper):
    """Minimum-norm solution for the current set of box support planes."""
    import clarabel

    n = normals.shape[1]
    a = sparse.csc_matrix(np.vstack((normals, -normals)))
    b = np.r_[upper, -lower]
    opts = clarabel.DefaultSettings()
    opts.verbose = False
    opts.tol_gap_abs = opts.tol_gap_rel = opts.tol_feas = 1e-10
    result = clarabel.DefaultSolver(
        sparse.eye(n, format="csc"),
        np.zeros(n),
        a,
        b,
        [clarabel.NonnegativeConeT(len(b))],
        opts,
    ).solve()
    if result.status == clarabel.SolverStatus.PrimalInfeasible:
        raise RuntimeError("SADF constraints infeasible")
    if result.status not in (clarabel.SolverStatus.Solved, clarabel.SolverStatus.AlmostSolved):
        feasible = linprog(np.zeros(n), A_ub=a, b_ub=b, bounds=(None, None), method="highs")
        if feasible.status == 2:
            raise RuntimeError("SADF constraints infeasible")
        raise RuntimeError(f"Projection failed with status {result.status}")
    return np.asarray(result.x)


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
    box: bool = False


class AxisQP:
    """Condensed quadratic cost for box uncertainty or paired scenarios.

    Use innovations e = w - mean. Free v absorbs M*mean. The scenario
    distribution is symmetric, hence nominal and feedback Hessian blocks
    separate. We solve BOTH blocks jointly whenever a constraint binds.
    """

    def __init__(self, cfg):
        self.cfg = cfg
        self.retries = 0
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
        if cfg.box:
            # Signed coordinate directions span the covariance and allow
            # exact support-function evaluation over the entire box.
            self.eps = np.eye(n) * cfg.sigma
        else:
            self.eps = np.vstack((draws, -draws))
        self.D = np.stack([lag_matrix(e) for e in self.eps])
        self.E = self.eps @ self.G.T
        hm = np.mean(self.D.transpose(0, 2, 1) @ self.H @ self.D, axis=0)
        self.fm = np.einsum("ski,sk->i", self.D, self.E @ self.BQ.T) / len(self.eps)
        self.native = cfg.box and acados.enabled()
        self.m = acados.solve(hm, self.fm)[0] if self.native else -np.linalg.solve(hm, self.fm)
        self.K = None if self.native else -np.linalg.solve(self.H, self.BQ)
        # Bounds on inputs and predicted states, including terminal tube.
        boxes = [cfg.corridor, cfg.vel_max] + ([cfg.accel_max] if d == 4 else [])
        self.sel = np.array([k * d + i for k in range(n) for i in range(len(boxes))])
        self.limits = np.r_[np.full(n, cfg.input_max), np.tile(boxes, n)].astype(float)
        self.limits[-len(boxes)] *= 0.8
        self.C = np.vstack((np.eye(n), self.B[self.sel]))
        self.off = np.column_stack((np.zeros_like(self.eps), self.E[:, self.sel]))
        self.feedback = self.C @ self.D
        response = self.feedback @ self.m + self.off
        self.margin = np.abs(response).sum(0) if cfg.box else response.max(0)
        # Whiten about the unconstrained solution z*. In coordinates
        # z=z*+W y, the remaining objective is ||y||^2/2. This avoids
        # poorly scaled torque / position rows in the fourth-order model.
        # Each box basis vector contributes to the covariance sum, while
        # equally likely ROS scenarios contribute to a sample average.
        hessian = block_diag(self.H, hm * n if cfg.box else hm)
        self.W = np.linalg.solve(np.linalg.cholesky(hessian).T, np.eye(2 * n - 1))
        if cfg.box:
            return
        self.A = np.vstack([np.column_stack((self.C, h)) for h in self.feedback])
        transformed = self.A @ self.W
        self.scale = np.linalg.norm(transformed, axis=1)
        self.normals = transformed / self.scale[:, None]

    def _robust(self, z, shift):
        """Separate violated box vertices until every row satisfies Eq. (11)."""
        n = self.cfg.horizon
        trial = z
        rows, lo, hi = [], [], []
        for _ in range(250):
            center = self.C @ trial[:n] + shift
            response = self.feedback @ trial[n:] + self.off
            gap = np.abs(center) + np.abs(response).sum(0) - self.limits
            j = gap.argmax()
            if gap[j] <= 2e-5:
                return trial
            vertex = np.sign(response[:, j]) * (1 if center[j] >= 0 else -1)
            rows.append(np.r_[self.C[j], vertex @ self.feedback[:, j]])
            offset = shift[j] + vertex @ self.off[:, j]
            lo.append(-self.limits[j] - offset)
            hi.append(self.limits[j] - offset)
            a = np.array(rows)
            transformed = a @ self.W
            scale = np.linalg.norm(transformed, axis=1)
            trial = self._constrained(
                z, np.array(lo), np.array(hi), a, scale, transformed / scale[:, None]
            )
        raise RuntimeError("Box constraint generation did not converge")

    def _constrained(self, z, lo, hi, a, scale, normals):
        # Constraint generation. If the optimizer over a subset satisfies
        # every omitted bound, it is also optimal for the full problem.
        lower, upper = (lo - a @ z) / scale, (hi - a @ z) / scale
        if self.cfg.box:
            y = None
            if self.native:
                try:
                    y = acados.solve(np.eye(len(z)), np.zeros(len(z)), normals, lower, upper)[0]
                except RuntimeError:
                    # Do not infer infeasibility from an IPM iteration or step limit.
                    self.retries += 1
            if y is None:
                y = project(normals, lower, upper)
            value = normals @ y
            if (np.maximum(lower - value, value - upper) * scale).max() > 2e-5:
                raise RuntimeError("Box QP residual exceeds tolerance")
            return z + self.W @ y
        rows = []
        y = np.zeros_like(z)
        for _ in range(len(lo) + 1):
            value = normals @ y
            gap = np.maximum(lower - value, value - upper)
            if (gap * scale).max() <= 2.0e-5:
                return z + self.W @ y
            worst = int(np.argmax(gap * scale))
            if worst in rows:
                raise RuntimeError("residual exceeds QP tolerance")
            rows.append(worst)
            solver = osqp.OSQP()
            solver.setup(
                P=sparse.eye(len(z), format="csc"),
                q=np.zeros_like(z),
                A=sparse.csc_matrix(normals[rows]),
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
                bounds = LinearConstraint(normals[rows], lower[rows], upper[rows])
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
                        A_ub=np.vstack((normals, -normals)),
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
        v = acados.solve(self.H, err @ self.BQ.T) if self.native else err @ self.K.T
        # Corridor applies to position error, other limits to absolute states.
        base = free[:, self.sel].copy()
        pos = self.sel % self.cfg.order == 0
        base[:, pos] = err[:, self.sel[pos]]
        shift = np.column_stack((np.zeros_like(v), base))
        active = np.any(np.abs(v @ self.C.T + shift) + self.margin > self.limits + 1e-9, axis=1)
        m = np.tile(self.m, (len(state), 1)) if details else None
        for i in np.flatnonzero(active):
            z = np.r_[v[i], self.m]
            if self.cfg.box:
                solution = self._robust(z, shift[i])
            else:
                offset = shift[i] + self.off
                lo, hi = (-self.limits - offset).ravel(), (self.limits - offset).ravel()
                solution = self._constrained(z, lo, hi, self.A, self.scale, self.normals)
            v[i] = solution[:n]
            if details:
                m[i] = solution[n:]
        if details:
            return v, m, active
        return v[:, 0], active
