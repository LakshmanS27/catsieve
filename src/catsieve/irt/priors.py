"""Prior distributions and gradients for 2PL IRT item parameters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import overload

import numpy as np
from numpy.typing import NDArray

_LOG_SQRT_2PI = 0.5 * float(np.log(2.0 * np.pi))


@dataclass(frozen=True)
class PriorConfig:
    """MAP prior configuration for 2PL slope-intercept parameters (a, d).

    When ``positive_a_only=False`` (diagnostic Pass 1), ``a`` uses a Normal
    prior so negative discrimination items are recovered cleanly.
    When ``positive_a_only=True`` (active bank Pass 2), ``a`` uses a LogNormal
    prior over ``(0, inf)``.
    """

    a_mean: float = 1.0
    a_std: float = 1.5
    log_a_mean: float = 0.0
    log_a_std: float = 0.75
    d_mean: float = 0.0
    d_std: float = 2.5

    def __post_init__(self) -> None:
        if self.a_std <= 0.0:
            raise ValueError(f"a_std must be positive, got {self.a_std}")
        if self.log_a_std <= 0.0:
            raise ValueError(f"log_a_std must be positive, got {self.log_a_std}")
        if self.d_std <= 0.0:
            raise ValueError(f"d_std must be positive, got {self.d_std}")

    @overload
    def neg_log_prior_and_grad(
        self,
        a: float,
        d: float,
        positive_a_only: bool = False,
    ) -> tuple[float, float, float]: ...

    @overload
    def neg_log_prior_and_grad(
        self,
        a: NDArray[np.float64],
        d: NDArray[np.float64],
        positive_a_only: bool = False,
    ) -> tuple[float, NDArray[np.float64], NDArray[np.float64]]: ...

    def neg_log_prior_and_grad(
        self,
        a: float | NDArray[np.float64],
        d: float | NDArray[np.float64],
        positive_a_only: bool = False,
    ) -> tuple[float, float | NDArray[np.float64], float | NDArray[np.float64]]:
        """Return total negative log-prior penalty and gradients wrt ``a`` and ``d``."""
        is_scalar = np.ndim(a) == 0 and np.ndim(d) == 0
        a_arr = np.asarray(a, dtype=np.float64)
        d_arr = np.asarray(d, dtype=np.float64)

        if positive_a_only:
            a_safe = np.maximum(a_arr, 1e-12)
            log_a = np.log(a_safe)
            z_a = (log_a - self.log_a_mean) / self.log_a_std
            var_log_a = self.log_a_std**2
            pen_a = 0.5 * (z_a**2) + log_a + np.log(self.log_a_std) + _LOG_SQRT_2PI
            grad_a = (log_a - self.log_a_mean + var_log_a) / (a_safe * var_log_a)
        else:
            var_a = self.a_std**2
            diff_a = a_arr - self.a_mean
            pen_a = 0.5 * (diff_a**2) / var_a + np.log(self.a_std) + _LOG_SQRT_2PI
            grad_a = diff_a / var_a

        var_d = self.d_std**2
        diff_d = d_arr - self.d_mean
        pen_d = 0.5 * (diff_d**2) / var_d + np.log(self.d_std) + _LOG_SQRT_2PI
        grad_d = diff_d / var_d

        total_penalty = float(np.sum(pen_a) + np.sum(pen_d))
        if is_scalar:
            return total_penalty, float(grad_a.item()), float(grad_d.item())
        return total_penalty, grad_a, grad_d

    def neg_log_prior_per_item(
        self,
        a: NDArray[np.float64],
        d: NDArray[np.float64],
        positive_a_only: bool = False,
    ) -> NDArray[np.float64]:
        """Return per-item negative log-prior vector of shape ``(N,)``."""
        a_arr = np.asarray(a, dtype=np.float64)
        d_arr = np.asarray(d, dtype=np.float64)
        if positive_a_only:
            a_safe = np.maximum(a_arr, 1e-12)
            log_a = np.log(a_safe)
            z_a = (log_a - self.log_a_mean) / self.log_a_std
            pen_a = 0.5 * (z_a**2) + log_a + np.log(self.log_a_std) + _LOG_SQRT_2PI
        else:
            diff_a = a_arr - self.a_mean
            pen_a = 0.5 * (diff_a**2) / (self.a_std**2) + np.log(self.a_std) + _LOG_SQRT_2PI
        diff_d = d_arr - self.d_mean
        pen_d = 0.5 * (diff_d**2) / (self.d_std**2) + np.log(self.d_std) + _LOG_SQRT_2PI
        return np.asarray(pen_a + pen_d, dtype=np.float64)

    def neg_log_prior_hess_diag(
        self,
        a: float | NDArray[np.float64],
        positive_a_only: bool = False,
    ) -> tuple[float | NDArray[np.float64], float]:
        """Return second derivatives ``(d2/da2, d2/dd2)`` of the negative log-prior."""
        is_scalar = np.ndim(a) == 0
        a_arr = np.asarray(a, dtype=np.float64)
        if positive_a_only:
            a_safe = np.maximum(a_arr, 1e-12)
            var_log_a = self.log_a_std**2
            hess_a = (1.0 - np.log(a_safe) + self.log_a_mean - var_log_a) / (
                (a_safe**2) * var_log_a
            )
        else:
            hess_a = np.full_like(a_arr, 1.0 / (self.a_std**2), dtype=np.float64)
        hess_d = 1.0 / (self.d_std**2)
        if is_scalar:
            return float(hess_a.item()), hess_d
        return hess_a, hess_d
