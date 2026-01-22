import numpy as np


def try_solve_qp_smoothing(f_des: np.ndarray, f_prev: np.ndarray, u_max: float):
    """Optional tiny QP smoothing layer.

    If cvxpy is available:
      min ||f - f_des||^2 + 0.1||f - f_prev||^2
      s.t. ||f||_2 <= u_max
    else:
      returns f_des.
    """
    try:
        import cvxpy as cp
    except Exception:
        return f_des

    f = cp.Variable(3)
    cost = cp.sum_squares(f - f_des) + 0.1 * cp.sum_squares(f - f_prev)
    constraints = [cp.norm(f, 2) <= float(u_max)]
    prob = cp.Problem(cp.Minimize(cost), constraints)
    prob.solve(solver=cp.OSQP, warm_start=True, verbose=False)
    if f.value is None:
        return f_des
    return np.array(f.value).reshape(3)
