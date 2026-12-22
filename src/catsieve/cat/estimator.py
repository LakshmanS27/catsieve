"""Bayesian latent ability (theta) estimators for 2PL Computerized Adaptive Testing."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
from numpy.polynomial.hermite import hermgauss
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import minimize_scalar
from scipy.special import expit


class ThetaEstimator(Protocol):
    """Protocol for estimating latent ability theta and its standard error."""

    def estimate(
        self,
        a: ArrayLike,
        b: ArrayLike,
        responses: ArrayLike,
    ) -> tuple[float, float]:
        """Return ``(theta_hat, se)`` given item parameters and binary responses."""


def _validate_prior(prior_mean: float, prior_std: float) -> None:
    if not np.isfinite(prior_mean):
        raise ValueError(f"prior_mean must be finite, got {prior_mean}")
    if not np.isfinite(prior_std) or prior_std <= 0.0:
        raise ValueError(f"prior_std must be positive and finite, got {prior_std}")


def _coerce_observations(
    a: ArrayLike,
    b: ArrayLike,
    responses: ArrayLike,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    y_arr = np.asarray(responses, dtype=np.float64)
    if a_arr.ndim != 1 or b_arr.ndim != 1 or y_arr.ndim != 1:
        raise ValueError("a, b, and responses must be 1D sequences")
    if not (a_arr.size == b_arr.size == y_arr.size):
        raise ValueError(
            f"Length mismatch: a={a_arr.size}, b={b_arr.size}, responses={y_arr.size}"
        )
    if y_arr.size > 0 and not np.all((y_arr == 0.0) | (y_arr == 1.0)):
        raise ValueError("responses must be binary (0 or 1)")
    return a_arr, b_arr, y_arr


@dataclass
class LaplaceThetaEstimator:
    """Maximum A Posteriori (MAP) ability estimator with Laplace standard error."""

    prior_mean: float = 0.0
    prior_std: float = 1.0
    theta_bounds: tuple[float, float] = (-6.0, 6.0)
    max_iter: int = 25
    tol: float = 1e-6

    def __post_init__(self) -> None:
        _validate_prior(self.prior_mean, self.prior_std)
        lo, hi = self.theta_bounds
        if not (np.isfinite(lo) and np.isfinite(hi)) or lo >= hi:
            raise ValueError(f"theta_bounds must be finite with lo < hi, got {self.theta_bounds}")
        if self.max_iter < 1:
            raise ValueError(f"max_iter must be >= 1, got {self.max_iter}")
        if self.tol <= 0.0:
            raise ValueError(f"tol must be > 0, got {self.tol}")

    def _log_posterior(
        self,
        theta: float,
        a: NDArray[np.float64],
        b: NDArray[np.float64],
        y: NDArray[np.float64],
    ) -> float:
        z = a * (theta - b)
        ll = float(np.sum(y * z - np.logaddexp(0.0, z)))
        prior = -0.5 * ((theta - self.prior_mean) / self.prior_std) ** 2
        return ll + prior

    def estimate(
        self,
        a: ArrayLike,
        b: ArrayLike,
        responses: ArrayLike,
        init_theta: float | None = None,
    ) -> tuple[float, float]:
        """Estimate MAP theta and Laplace SE via damped Newton-Raphson with bounded fallback."""
        a_arr, b_arr, y_arr = _coerce_observations(a, b, responses)
        lo, hi = self.theta_bounds
        if y_arr.size == 0:
            return float(np.clip(self.prior_mean, lo, hi)), float(self.prior_std)

        inv_var = 1.0 / (self.prior_std**2)
        start = self.prior_mean if init_theta is None else init_theta
        theta = float(np.clip(start, lo, hi))
        cur_lp = self._log_posterior(theta, a_arr, b_arr, y_arr)
        converged = False

        for _ in range(self.max_iter):
            p = expit(a_arr * (theta - b_arr))
            grad = -(theta - self.prior_mean) * inv_var + float(np.sum(a_arr * (y_arr - p)))
            info = inv_var + float(np.sum((a_arr**2) * p * (1.0 - p)))

            if (theta <= lo + 1e-12 and grad <= 0.0) or (theta >= hi - 1e-12 and grad >= 0.0):
                converged = True
                break

            raw_step = grad / info
            if abs(raw_step) < self.tol:
                converged = True
                break

            step = float(np.clip(raw_step, -2.0, 2.0))
            alpha = 1.0
            accepted = False
            for _bt in range(20):
                cand = float(np.clip(theta + alpha * step, lo, hi))
                cand_lp = self._log_posterior(cand, a_arr, b_arr, y_arr)
                if np.isfinite(cand_lp) and cand_lp >= cur_lp - 1e-12:
                    delta = abs(cand - theta)
                    theta = cand
                    cur_lp = cand_lp
                    accepted = True
                    if delta < self.tol and abs(alpha * step) < self.tol:
                        converged = True
                    break
                alpha *= 0.5

            if not accepted or converged:
                break

        if not converged:
            res = minimize_scalar(
                lambda t: -self._log_posterior(float(t), a_arr, b_arr, y_arr),
                bounds=(lo, hi),
                method="bounded",
            )
            if np.isfinite(res.x):
                theta = float(res.x)

        p_final = expit(a_arr * (theta - b_arr))
        info_final = inv_var + float(np.sum((a_arr**2) * p_final * (1.0 - p_final)))
        se = 1.0 / float(np.sqrt(info_final))
        return float(theta), float(se)


@dataclass
class EAPThetaEstimator:
    """Expected A Posteriori (EAP) estimator via 1D Gauss-Hermite quadrature."""

    prior_mean: float = 0.0
    prior_std: float = 1.0
    n_quadrature: int = 61
    _nodes: NDArray[np.float64] = field(init=False, repr=False)
    _log_prior_weights: NDArray[np.float64] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        _validate_prior(self.prior_mean, self.prior_std)
        if self.n_quadrature < 3:
            raise ValueError(f"n_quadrature must be >= 3, got {self.n_quadrature}")
        nodes, weights = hermgauss(self.n_quadrature)
        self._nodes = self.prior_mean + np.sqrt(2.0) * self.prior_std * np.asarray(
            nodes, dtype=np.float64
        )
        prior_weights = np.asarray(weights, dtype=np.float64) / np.sqrt(np.pi)
        self._log_prior_weights = np.log(prior_weights)

    def estimate(
        self,
        a: ArrayLike,
        b: ArrayLike,
        responses: ArrayLike,
    ) -> tuple[float, float]:
        """Return posterior mean and posterior SD using Gauss-Hermite quadrature."""
        a_arr, b_arr, y_arr = _coerce_observations(a, b, responses)
        if y_arr.size == 0:
            return float(self.prior_mean), float(self.prior_std)

        z = a_arr[None, :] * (self._nodes[:, None] - b_arr[None, :])
        log_lik = np.sum(y_arr[None, :] * z - np.logaddexp(0.0, z), axis=1)
        log_post = self._log_prior_weights + log_lik
        log_post -= np.max(log_post)
        post_w = np.exp(log_post)
        post_w /= np.sum(post_w)

        mean = float(np.sum(post_w * self._nodes))
        var = float(np.sum(post_w * ((self._nodes - mean) ** 2)))
        return mean, float(np.sqrt(max(var, 0.0)))
