"""Marginal Maximum A Posteriori (MMAP) EM calibrator for 2PL IRT."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize
from scipy.special import logsumexp

from catsieve.irt.model import log_one_minus_sigmoid, log_sigmoid, sigmoid
from catsieve.irt.priors import PriorConfig
from catsieve.types import EvalMatrix


@dataclass
class EMConfig:
    """Configuration for Gauss-Hermite EM calibration of 2PL IRT parameters."""

    n_quadrature: int = 41
    max_iter: int = 150
    tol: float = 1e-4
    positive_a_only: bool = False
    a_bounds: tuple[float, float] | None = None
    d_bounds: tuple[float, float] = (-12.0, 12.0)
    m_step_maxiter: int = 15
    m_step_method: Literal["newton_lbfgsb", "lbfgsb"] = "newton_lbfgsb"
    prior: PriorConfig = field(default_factory=PriorConfig)

    def __post_init__(self) -> None:
        if self.n_quadrature < 3:
            raise ValueError(f"n_quadrature must be >= 3, got {self.n_quadrature}")
        if self.max_iter < 1:
            raise ValueError(f"max_iter must be >= 1, got {self.max_iter}")
        if self.tol <= 0.0:
            raise ValueError(f"tol must be positive, got {self.tol}")
        if self.a_bounds is None:
            self.a_bounds = (1e-3, 8.0) if self.positive_a_only else (-4.0, 8.0)
        if self.a_bounds[0] >= self.a_bounds[1]:
            raise ValueError(f"Invalid a_bounds: {self.a_bounds}")
        if self.positive_a_only and self.a_bounds[0] <= 0.0:
            raise ValueError(f"positive_a_only=True requires a_bounds[0] > 0, got {self.a_bounds}")
        if self.d_bounds[0] >= self.d_bounds[1]:
            raise ValueError(f"Invalid d_bounds: {self.d_bounds}")


@dataclass
class EMResult:
    """Fitted 2PL IRT parameters, latent abilities, and EM convergence diagnostics."""

    a: NDArray[np.float64]
    d: NDArray[np.float64]
    b: list[float | None]
    se_a: NDArray[np.float64]
    se_d: NDArray[np.float64]
    theta_eap: NDArray[np.float64]
    theta_se: NDArray[np.float64]
    log_posterior: float
    converged: bool
    n_iter: int
    history: list[float]


class EMCalibrator:
    """Vectorized Gauss-Hermite EM calibrator for masked binary 2PL matrices."""

    def __init__(self, config: EMConfig | None = None) -> None:
        self.config = config if config is not None else EMConfig()
        self._a_bounds: tuple[float, float] = (
            self.config.a_bounds
            if self.config.a_bounds is not None
            else ((1e-3, 8.0) if self.config.positive_a_only else (-4.0, 8.0))
        )
        x, w = np.polynomial.hermite.hermgauss(self.config.n_quadrature)
        self.nodes: NDArray[np.float64] = np.sqrt(2.0) * np.asarray(x, dtype=np.float64)
        self.log_weights: NDArray[np.float64] = np.log(
            np.asarray(w, dtype=np.float64) / np.sqrt(np.pi)
        )

    def _mstep_obj_and_grad(
        self,
        a: NDArray[np.float64],
        d: NDArray[np.float64],
        r_qj: NDArray[np.float64],
        n_qj: NDArray[np.float64],
    ) -> tuple[float, NDArray[np.float64], NDArray[np.float64]]:
        """Vectorized expected negative log-posterior and gradients for ``N`` items."""
        z = self.nodes[:, None] * a[None, :] + d[None, :]
        nll = float(np.sum(n_qj * np.logaddexp(0.0, z) - r_qj * z))
        p = np.asarray(sigmoid(z), dtype=np.float64)
        diff = n_qj * p - r_qj
        grad_a_lik = self.nodes @ diff
        grad_d_lik = np.sum(diff, axis=0)

        pen, grad_a_pri, grad_d_pri = self.config.prior.neg_log_prior_and_grad(
            a, d, positive_a_only=self.config.positive_a_only
        )
        return nll + pen, grad_a_lik + grad_a_pri, grad_d_lik + grad_d_pri

    def item_mstep_obj_and_grad(
        self,
        params: NDArray[np.float64],
        r_j: NDArray[np.float64],
        n_j: NDArray[np.float64],
    ) -> tuple[float, NDArray[np.float64]]:
        """Expected negative log-posterior and analytical gradient for one item."""
        obj, ga, gd = self._mstep_obj_and_grad(
            params[0:1], params[1:2], r_j[:, None], n_j[:, None]
        )
        return obj, np.array([float(ga[0]), float(gd[0])], dtype=np.float64)

    def _e_step(
        self,
        y_obs: NDArray[np.float64],
        y_zero: NDArray[np.float64],
        a: NDArray[np.float64],
        d: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], float]:
        """Compute posterior quadrature weights ``gamma`` (M, Q) and marginal log-likelihood."""
        logits = self.nodes[:, None] * a[None, :] + d[None, :]
        log_p = log_sigmoid(logits)
        log_1mp = log_one_minus_sigmoid(logits)
        log_lik = y_obs @ log_p.T + y_zero @ log_1mp.T
        log_joint = log_lik + self.log_weights[None, :]
        log_marg = np.asarray(logsumexp(log_joint, axis=1, keepdims=True), dtype=np.float64)
        gamma = np.exp(log_joint - log_marg)
        return gamma, float(np.sum(log_marg))

    def _newton_m_step(
        self,
        r_qj: NDArray[np.float64],
        n_qj: NDArray[np.float64],
        a_init: NDArray[np.float64],
        d_init: NDArray[np.float64],
        n_newton: int = 3,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Fast vectorized 2D damped Newton step across all ``N`` decoupled items."""
        a_cur = a_init.copy()
        d_cur = d_init.copy()
        a_lo, a_hi = self._a_bounds
        d_lo, d_hi = self.config.d_bounds

        for _ in range(n_newton):
            z = self.nodes[:, None] * a_cur[None, :] + d_cur[None, :]
            p = np.asarray(sigmoid(z), dtype=np.float64)
            diff = n_qj * p - r_qj
            ga_lik = self.nodes @ diff
            gd_lik = np.sum(diff, axis=0)
            _, ga_pri, gd_pri = self.config.prior.neg_log_prior_and_grad(
                a_cur, d_cur, positive_a_only=self.config.positive_a_only
            )
            ga = ga_lik + ga_pri
            gd = gd_lik + gd_pri

            w = n_qj * p * (1.0 - p)
            h_pri_aa, h_pri_dd = self.config.prior.neg_log_prior_hess_diag(
                a_cur, positive_a_only=self.config.positive_a_only
            )
            h00 = np.maximum(
                np.sum(w * (self.nodes[:, None] ** 2), axis=0) + h_pri_aa, 1e-4
            )
            h01 = np.sum(w * self.nodes[:, None], axis=0)
            h11 = np.maximum(np.sum(w, axis=0) + float(h_pri_dd), 1e-4)

            det = h00 * h11 - h01 * h01
            safe = det > 1e-10
            da = np.zeros_like(a_cur)
            dd = np.zeros_like(d_cur)
            da[safe] = (h11[safe] * ga[safe] - h01[safe] * gd[safe]) / det[safe]
            dd[safe] = (h00[safe] * gd[safe] - h01[safe] * ga[safe]) / det[safe]

            da = np.clip(da, -1.5, 1.5)
            dd = np.clip(dd, -2.0, 2.0)

            cur_pri = self.config.prior.neg_log_prior_per_item(
                a_cur, d_cur, positive_a_only=self.config.positive_a_only
            )
            cur_item_obj = np.sum(n_qj * np.logaddexp(0.0, z) - r_qj * z, axis=0) + cur_pri
            alpha = np.ones_like(a_cur)
            for _ls in range(6):
                a_try = np.clip(a_cur - alpha * da, a_lo, a_hi)
                d_try = np.clip(d_cur - alpha * dd, d_lo, d_hi)
                z_try = self.nodes[:, None] * a_try[None, :] + d_try[None, :]
                try_pri = self.config.prior.neg_log_prior_per_item(
                    a_try, d_try, positive_a_only=self.config.positive_a_only
                )
                try_obj = (
                    np.sum(n_qj * np.logaddexp(0.0, z_try) - r_qj * z_try, axis=0) + try_pri
                )
                worse = try_obj > cur_item_obj + 1e-8
                if not np.any(worse):
                    a_cur, d_cur = a_try, d_try
                    break
                alpha[worse] *= 0.5
            else:
                improved = try_obj <= cur_item_obj + 1e-8
                a_cur = np.where(improved, a_try, a_cur)
                d_cur = np.where(improved, d_try, d_cur)

        return a_cur, d_cur

    def _m_step(
        self,
        r_qj: NDArray[np.float64],
        n_qj: NDArray[np.float64],
        a_init: NDArray[np.float64],
        d_init: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Update all ``N`` item parameters jointly via O(Q) sufficient statistics."""
        n_items = r_qj.shape[1]
        x0 = np.concatenate([a_init, d_init])
        bounds = [self._a_bounds] * n_items + [self.config.d_bounds] * n_items

        def objective(x: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
            obj, ga, gd = self._mstep_obj_and_grad(x[:n_items], x[n_items:], r_qj, n_qj)
            return obj, np.concatenate([ga, gd])

        res = minimize(
            objective,
            x0,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": self.config.m_step_maxiter, "ftol": 1e-8},
        )
        a_new = np.clip(res.x[:n_items], self._a_bounds[0], self._a_bounds[1]).astype(np.float64)
        d_new = np.clip(
            res.x[n_items:], self.config.d_bounds[0], self.config.d_bounds[1]
        ).astype(np.float64)
        return a_new, d_new

    def _compute_item_ses(
        self,
        n_qj: NDArray[np.float64],
        a: NDArray[np.float64],
        d: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Compute asymptotic SEs from inverse 2x2 Hessian of expected neg log-posterior."""
        n_items = len(a)
        logits = self.nodes[:, None] * a[None, :] + d[None, :]
        p = np.asarray(sigmoid(logits), dtype=np.float64)
        weights = n_qj * p * (1.0 - p)

        h_lik_aa = np.sum(weights * (self.nodes[:, None] ** 2), axis=0)
        h_lik_ad = np.sum(weights * self.nodes[:, None], axis=0)
        h_lik_dd = np.sum(weights, axis=0)

        h_pri_aa, h_pri_dd = self.config.prior.neg_log_prior_hess_diag(
            a, positive_a_only=self.config.positive_a_only
        )
        h00 = h_lik_aa + np.asarray(h_pri_aa, dtype=np.float64)
        h01 = h_lik_ad
        h11 = h_lik_dd + float(h_pri_dd)

        det = h00 * h11 - h01 * h01
        valid = (h00 > 0.0) & (h11 > 0.0) & (det > 1e-12)

        se_a = np.full(n_items, np.nan, dtype=np.float64)
        se_d = np.full(n_items, np.nan, dtype=np.float64)
        se_a[valid] = np.sqrt(h11[valid] / det[valid])
        se_d[valid] = np.sqrt(h00[valid] / det[valid])
        return se_a, se_d

    def _compute_log_posterior(
        self,
        total_log_lik: float,
        a: NDArray[np.float64],
        d: NDArray[np.float64],
    ) -> float:
        pen, _, _ = self.config.prior.neg_log_prior_and_grad(
            a, d, positive_a_only=self.config.positive_a_only
        )
        return total_log_lik - pen

    def fit(self, matrix: EvalMatrix) -> EMResult:
        """Fit 2PL IRT parameters and checkpoint EAP abilities via EM."""
        if matrix.n_checkpoints == 0 or matrix.n_items == 0:
            raise ValueError("EvalMatrix must have at least 1 checkpoint and 1 item")

        m_obs = matrix.mask.astype(np.float64)
        y_obs = (matrix.responses * matrix.mask).astype(np.float64)
        y_zero = m_obs - y_obs

        pass_rates = matrix.item_pass_rates()
        p_init = np.where(np.isnan(pass_rates), 0.5, np.clip(pass_rates, 0.01, 0.99))
        a_init_val = float(np.clip(1.0, self._a_bounds[0], self._a_bounds[1]))
        a = np.full(matrix.n_items, a_init_val, dtype=np.float64)
        d = np.clip(
            np.log(p_init / (1.0 - p_init)),
            self.config.d_bounds[0],
            self.config.d_bounds[1],
        ).astype(np.float64)

        gamma, total_log_lik = self._e_step(y_obs, y_zero, a, d)
        prev_lp = self._compute_log_posterior(total_log_lik, a, d)
        history: list[float] = []
        converged = False
        n_iter = 0

        for it in range(1, self.config.max_iter + 1):
            n_iter = it
            r_qj = gamma.T @ y_obs
            n_qj = gamma.T @ m_obs

            if self.config.m_step_method == "lbfgsb":
                a_new, d_new = self._m_step(r_qj, n_qj, a, d)
            else:
                a_new, d_new = self._newton_m_step(r_qj, n_qj, a, d)
            gamma, total_log_lik = self._e_step(y_obs, y_zero, a_new, d_new)
            curr_lp = self._compute_log_posterior(total_log_lik, a_new, d_new)
            history.append(curr_lp)

            lp_change = abs(curr_lp - prev_lp)
            param_change = max(
                float(np.max(np.abs(a_new - a))),
                float(np.max(np.abs(d_new - d))),
            )
            a, d = a_new, d_new
            prev_lp = curr_lp

            if lp_change < self.config.tol and param_change < 1e-2:
                converged = True
                break

        if self.config.m_step_method == "newton_lbfgsb":
            r_qj_final = gamma.T @ y_obs
            n_qj_final = gamma.T @ m_obs
            a, d = self._m_step(r_qj_final, n_qj_final, a, d)
            gamma, total_log_lik = self._e_step(y_obs, y_zero, a, d)
            prev_lp = self._compute_log_posterior(total_log_lik, a, d)
        else:
            n_qj_final = gamma.T @ m_obs
        se_a, se_d = self._compute_item_ses(n_qj_final, a, d)

        theta_eap = gamma @ self.nodes
        theta_var = np.maximum(0.0, gamma @ (self.nodes**2) - theta_eap**2)
        theta_se = np.sqrt(theta_var)

        b: list[float | None] = [
            float(-d_j / a_j) if abs(float(a_j)) > 1e-6 else None
            for a_j, d_j in zip(a, d, strict=True)
        ]

        return EMResult(
            a=a,
            d=d,
            b=b,
            se_a=se_a,
            se_d=se_d,
            theta_eap=theta_eap,
            theta_se=theta_se,
            log_posterior=prev_lp,
            converged=converged,
            n_iter=n_iter,
            history=history,
        )
