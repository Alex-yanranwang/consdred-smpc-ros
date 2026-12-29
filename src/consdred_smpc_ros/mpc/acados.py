"""Optional ACADOS dense QP solver for Eq. (11)."""

import ctypes
import os
from functools import lru_cache

import numpy as np


def enabled():
    return bool(os.getenv("CONSDRED_ACADOS"))


@lru_cache(maxsize=1)
def _solver(path):
    fn = ctypes.CDLL(path).solve_sadf
    fn.restype = ctypes.c_int
    fn.argtypes = [ctypes.c_int] * 3 + [
        np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    ] * 6
    return fn


def solve(h, g, c=None, lower=None, upper=None):
    """Minimize 0.5 x' H x + g' x for each row of g, with shared bounds."""
    gradient = np.ascontiguousarray(np.atleast_2d(g), dtype=float)
    count, n = gradient.shape
    if c is None:
        c = np.empty((0, n))
        lower = upper = np.empty(0)
    m = len(c)
    if h.shape != (n, n) or c.shape != (m, n) or lower.shape != (m,) or upper.shape != (m,):
        raise ValueError("incompatible QP dimensions")
    output = np.empty_like(gradient)
    fn = _solver(os.environ["CONSDRED_ACADOS"])
    status = fn(
        n,
        m,
        count,
        np.ascontiguousarray(h.T, dtype=float),
        gradient,
        np.ascontiguousarray(c.T, dtype=float),
        np.ascontiguousarray(lower, dtype=float),
        np.ascontiguousarray(upper, dtype=float),
        output,
    )
    if status or not np.isfinite(output).all():
        raise RuntimeError(f"ACADOS dense QP failed with status {status}")
    return output
