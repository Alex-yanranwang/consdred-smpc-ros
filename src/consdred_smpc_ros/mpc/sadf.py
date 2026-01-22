import numpy as np


def affine_disturbance_feedback(v_seq: np.ndarray, M: np.ndarray, w_seq: np.ndarray) -> np.ndarray:
    """SADF hook: u = v + M w (stacked horizon).

    In the paper, M has a simplified structured form (lower block Toeplitz).
    This function is provided as a placeholder for your full SMPC solver implementation.
    """
    H, nu = v_seq.shape
    w_flat = w_seq.reshape(-1)
    u_flat = v_seq.reshape(-1) + M @ w_flat
    return u_flat.reshape(H, nu)
