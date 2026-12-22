"""Tests for catsieve.irt priors and EM calibrator."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import check_grad

from catsieve.irt import (
    EMCalibrator,
    EMConfig,
    PriorConfig,
    prob_2pl,
)
from catsieve.types import CheckpointMeta, EvalMatrix, ItemMeta


def _make_synthetic_matrix(
    n_checkpoints: int,
    n_items: int,
    missing_rate: float = 0.0,
    seed: int = 42,
) -> tuple[EvalMatrix, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    theta_true = rng.normal(0.0, 1.0, size=n_checkpoints)
    a_true = rng.uniform(0.5, 2.5, size=n_items)
    b_true = rng.normal(0.0, 1.0, size=n_items)

    probs = np.asarray(prob_2pl(theta_true[:, None], a_true[None, :], b_true[None, :]))
    responses = (rng.random(size=(n_checkpoints, n_items)) < probs).astype(np.uint8)
    mask = rng.random(size=(n_checkpoints, n_items)) >= missing_rate
    # Ensure every checkpoint and item has at least 2 observations
    for i in range(n_checkpoints):
        if mask[i].sum() < 2:
            mask[i, :2] = True
    for j in range(n_items):
        if mask[:, j].sum() < 2:
            mask[:2, j] = True

    responses = np.where(mask, responses, 0).astype(np.uint8)
    checkpoints = [CheckpointMeta(checkpoint_id=f"ckpt_{i}") for i in range(n_checkpoints)]
    items = [ItemMeta(item_id=f"item_{j}") for j in range(n_items)]
    matrix = EvalMatrix(responses=responses, mask=mask, checkpoints=checkpoints, items=items)
    return matrix, theta_true, a_true, b_true


@pytest.mark.parametrize("positive_a_only", [False, True])
def test_prior_analytical_grad_matches_finite_diff(positive_a_only: bool) -> None:
    prior = PriorConfig()

    def fn(x: np.ndarray) -> float:
        pen, _, _ = prior.neg_log_prior_and_grad(
            float(x[0]), float(x[1]), positive_a_only=positive_a_only
        )
        return pen

    def grad(x: np.ndarray) -> np.ndarray:
        _, ga, gd = prior.neg_log_prior_and_grad(
            float(x[0]), float(x[1]), positive_a_only=positive_a_only
        )
        return np.array([ga, gd], dtype=np.float64)

    test_points = [np.array([1.2, -0.7]), np.array([0.4, 1.5]), np.array([2.5, 0.0])]
    if not positive_a_only:
        test_points.append(np.array([-1.1, 0.8]))

    for pt in test_points:
        err = check_grad(fn, grad, pt, epsilon=1e-7)
        assert err < 1e-5


@pytest.mark.parametrize("positive_a_only", [False, True])
def test_mstep_analytical_grad_matches_finite_diff(positive_a_only: bool) -> None:
    cfg = EMConfig(n_quadrature=21, positive_a_only=positive_a_only)
    cal = EMCalibrator(cfg)
    rng = np.random.default_rng(7)
    n_j = rng.uniform(0.5, 10.0, size=cfg.n_quadrature)
    r_j = rng.uniform(0.0, n_j)

    def fn(x: np.ndarray) -> float:
        val, _ = cal.item_mstep_obj_and_grad(x, r_j, n_j)
        return val

    def grad(x: np.ndarray) -> np.ndarray:
        _, g = cal.item_mstep_obj_and_grad(x, r_j, n_j)
        return g

    points = [np.array([0.8, -0.3]), np.array([1.9, 1.2])]
    if not positive_a_only:
        points.append(np.array([-0.9, 0.4]))

    for pt in points:
        err = check_grad(fn, grad, pt, epsilon=1e-7)
        assert err < 1e-4


def test_em_parameter_recovery_with_30pct_missingness() -> None:
    matrix, theta_true, a_true, b_true = _make_synthetic_matrix(
        n_checkpoints=450,
        n_items=100,
        missing_rate=0.30,
        seed=123,
    )
    cal = EMCalibrator(EMConfig(n_quadrature=41, max_iter=150, tol=1e-4, positive_a_only=False))
    res = cal.fit(matrix)

    assert res.converged
    assert res.n_iter <= 150
    assert len(res.history) == res.n_iter
    # EM log-posterior should be monotonically non-decreasing (within numerical tolerance)
    diffs = np.diff(res.history)
    assert np.all(diffs >= -1e-6)

    b_hat = np.asarray([np.nan if v is None else v for v in res.b], dtype=np.float64)
    assert np.all(np.isfinite(b_hat))
    assert np.all(np.isfinite(res.se_a)) and np.all(res.se_a > 0.0)
    assert np.all(np.isfinite(res.se_d)) and np.all(res.se_d > 0.0)
    assert np.all(np.isfinite(res.theta_se)) and np.all(res.theta_se > 0.0)

    corr_a = float(np.corrcoef(res.a, a_true)[0, 1])
    corr_b = float(np.corrcoef(b_hat, b_true)[0, 1])
    corr_theta = float(np.corrcoef(res.theta_eap, theta_true)[0, 1])

    assert corr_a > 0.90, f"corr(a_hat, a_true)={corr_a:.4f}"
    assert corr_b > 0.95, f"corr(b_hat, b_true)={corr_b:.4f}"
    assert corr_theta > 0.95, f"corr(theta_hat, theta_true)={corr_theta:.4f}"


def test_em_logsumexp_overflow_safety_large_item_bank() -> None:
    matrix, _, _, _ = _make_synthetic_matrix(
        n_checkpoints=40,
        n_items=2000,
        missing_rate=0.20,
        seed=99,
    )
    cal = EMCalibrator(EMConfig(n_quadrature=41, max_iter=3, positive_a_only=True))
    res = cal.fit(matrix)

    assert np.isfinite(res.log_posterior)
    assert np.all(np.isfinite(res.a)) and np.all(res.a > 0.0)
    assert np.all(np.isfinite(res.d))
    assert np.all(np.isfinite(res.theta_eap))
    assert np.all(np.isfinite(res.theta_se))


def test_em_config_defaults_and_unobserved_item() -> None:
    cfg_unconstrained = EMConfig(positive_a_only=False)
    assert cfg_unconstrained.a_bounds == (-4.0, 8.0)

    cfg_positive = EMConfig(positive_a_only=True)
    assert cfg_positive.a_bounds == (1e-3, 8.0)

    matrix, _, _, _ = _make_synthetic_matrix(n_checkpoints=30, n_items=10, seed=11)
    # Mask out item 0 completely
    matrix.mask[:, 0] = False
    matrix.responses[:, 0] = 0
    res = EMCalibrator(EMConfig(max_iter=20)).fit(matrix)
    assert np.isfinite(res.a[0])
    assert np.isfinite(res.d[0])
    assert (res.b[0] is None) if abs(float(res.a[0])) <= 1e-6 else np.isfinite(res.b[0])
