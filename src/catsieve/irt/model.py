"""2-Parameter Item Response Theory (2PL IRT) mathematical primitives."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def sigmoid(x: NDArray[np.float64] | float) -> NDArray[np.float64] | float:
    """Numerically stable logistic sigmoid function."""
    arr = np.asarray(x, dtype=np.float64)
    out = np.empty_like(arr, dtype=np.float64)
    pos = arr >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-arr[pos]))
    neg_exp = np.exp(arr[~pos])
    out[~pos] = neg_exp / (1.0 + neg_exp)
    if np.ndim(x) == 0:
        return float(out.item())
    return out


def log_sigmoid(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Numerically stable log(sigmoid(x)) = -logaddexp(0, -x)."""
    return -np.logaddexp(0.0, -np.asarray(x, dtype=np.float64))


def log_one_minus_sigmoid(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Numerically stable log(1 - sigmoid(x)) = -logaddexp(0, x)."""
    return -np.logaddexp(0.0, np.asarray(x, dtype=np.float64))


def prob_2pl_slope_intercept(
    theta: NDArray[np.float64] | float,
    a: NDArray[np.float64] | float,
    d: NDArray[np.float64] | float,
) -> NDArray[np.float64] | float:
    """2PL probability P(y=1 | theta, a, d) = sigmoid(a * theta + d)."""
    return sigmoid(np.asarray(a, dtype=np.float64) * np.asarray(theta, dtype=np.float64) + d)


def prob_2pl(
    theta: NDArray[np.float64] | float,
    a: NDArray[np.float64] | float,
    b: NDArray[np.float64] | float,
) -> NDArray[np.float64] | float:
    """2PL probability P(y=1 | theta, a, b) = sigmoid(a * (theta - b))."""
    return sigmoid(np.asarray(a, dtype=np.float64) * (np.asarray(theta, dtype=np.float64) - b))


def fisher_info_2pl(
    theta: NDArray[np.float64] | float,
    a: NDArray[np.float64] | float,
    b: NDArray[np.float64] | float,
) -> NDArray[np.float64] | float:
    """Item Fisher information I_j(theta) = a_j^2 * p_j(theta) * (1 - p_j(theta))."""
    a_arr = np.asarray(a, dtype=np.float64)
    p = np.asarray(prob_2pl(theta, a_arr, b), dtype=np.float64)
    info = (a_arr**2) * p * (1.0 - p)
    if np.ndim(theta) == 0 and np.ndim(a) == 0 and np.ndim(b) == 0:
        return float(info.item())
    return info


def test_info_2pl(
    theta: NDArray[np.float64] | float,
    a: NDArray[np.float64],
    b: NDArray[np.float64],
) -> NDArray[np.float64] | float:
    """Total Test Information Function sum_j I_j(theta) across items."""
    theta_arr = np.asarray(theta, dtype=np.float64)
    if theta_arr.ndim == 0:
        return float(np.sum(fisher_info_2pl(float(theta_arr), a, b)))
    info_mat = np.asarray(
        fisher_info_2pl(theta_arr[:, None], a[None, :], b[None, :]),
        dtype=np.float64,
    )
    return np.asarray(np.sum(info_mat, axis=1), dtype=np.float64)


def projected_bank_accuracy(
    theta: float,
    a: NDArray[np.float64],
    b: NDArray[np.float64],
    se: float | None = None,
    z: float = 1.96,
) -> tuple[float, float, float]:
    """Compute expected accuracy across a calibrated item bank and monotonic CI.

    Because all items in an active bank have positive discrimination ``a > 0``,
    the expected full-bank accuracy ``mean_j sigmoid(a_j * (theta - b_j))`` is
    strictly monotonic in ``theta``, preserving exact quantile coverage from
    ``[theta - z * se, theta + z * se]``.
    """
    if len(a) == 0:
        return 0.0, 0.0, 0.0
    p_hat = float(np.mean(prob_2pl(theta, a, b)))
    if se is None or not np.isfinite(se) or se <= 0.0:
        return p_hat, p_hat, p_hat
    p_low = float(np.mean(prob_2pl(theta - z * se, a, b)))
    p_high = float(np.mean(prob_2pl(theta + z * se, a, b)))
    return p_hat, min(p_low, p_high), max(p_low, p_high)
