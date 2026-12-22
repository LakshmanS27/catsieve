"""Differential Item Functioning (DIF) audit across evaluation context strata."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.stats import chi2

from catsieve.irt.model import sigmoid
from catsieve.types import EvalMatrix


@dataclass(frozen=True)
class DIFItemResult:
    """DIF test summary for a single benchmark item."""

    item_id: str
    p_value: float | None
    q_value: float | None
    strata: str | None
    flagged: bool


@dataclass(frozen=True)
class DIFAuditResult:
    """Aggregate result of running DIF audits across context fingerprint fields."""

    strata_audited: list[str]
    item_results: dict[str, DIFItemResult]


def benjamini_hochberg(p_values: Sequence[float] | NDArray[np.float64]) -> NDArray[np.float64]:
    """Compute Benjamini-Hochberg FDR adjusted q-values for a vector of p-values."""
    p = np.asarray(p_values, dtype=np.float64)
    m = p.size
    if m == 0:
        return np.empty(0, dtype=np.float64)

    order = np.argsort(p, kind="mergesort")
    ranked_p = p[order]
    ranks = np.arange(1, m + 1, dtype=np.float64)
    raw_q = (m / ranks) * ranked_p
    monotone_q = np.minimum.accumulate(raw_q[::-1])[::-1]
    clipped_q = np.clip(monotone_q, 0.0, 1.0)

    q_values = np.empty(m, dtype=np.float64)
    q_values[order] = clipped_q
    return q_values


def _extract_group_labels(matrix: EvalMatrix, field_name: str) -> list[str | None]:
    """Extract stratum labels for checkpoints, returning None for unknown/missing."""
    labels: list[str | None] = []
    for ckpt in matrix.checkpoints:
        fp = ckpt.fingerprint
        raw = getattr(fp, field_name) if hasattr(fp, field_name) else fp.extra.get(field_name)
        if raw is None:
            labels.append(None)
            continue
        text = str(raw)
        labels.append(None if text == "unknown" else text)
    return labels


def _fit_logistic(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    init_beta: NDArray[np.float64],
    l2_reg: float = 1e-6,
    max_iter: int = 20,
    tol: float = 1e-6,
) -> tuple[NDArray[np.float64], float]:
    """Fit binary logistic regression via damped Newton/IRLS and return (beta, log-lik)."""
    beta = np.clip(np.asarray(init_beta, dtype=np.float64), -15.0, 15.0)
    k = x.shape[1]
    eye = np.eye(k, dtype=np.float64) * l2_reg

    def _pen_nll(b: NDArray[np.float64]) -> float:
        z = x @ b
        return float(np.sum(np.logaddexp(0.0, z) - y * z)) + 0.5 * l2_reg * float(np.dot(b, b))

    cur_obj = _pen_nll(beta)
    for _ in range(max_iter):
        z = x @ beta
        p = np.asarray(sigmoid(z), dtype=np.float64)
        grad = x.T @ (p - y) + l2_reg * beta
        w = p * (1.0 - p)
        hess = (x.T * w) @ x + eye
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            break
        if float(np.max(np.abs(step))) < tol:
            break

        alpha = 1.0
        accepted = False
        while alpha >= 1e-3:
            cand = np.clip(beta - alpha * step, -15.0, 15.0)
            cand_obj = _pen_nll(cand)
            if cand_obj <= cur_obj + 1e-12:
                beta = cand
                cur_obj = cand_obj
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            break

    z_hat = x @ beta
    log_lik = -float(np.sum(np.logaddexp(0.0, z_hat) - y * z_hat))
    return beta, log_lik


def _test_item_dif_lrt(
    y: NDArray[np.float64],
    theta: NDArray[np.float64],
    group_codes: NDArray[np.intp],
    n_groups: int,
) -> float:
    """Compute likelihood-ratio chi-square p-value for uniform & non-uniform DIF."""
    if np.all(y == 0.0) or np.all(y == 1.0):
        return 1.0

    n_obs = len(y)
    x_null = np.column_stack([np.ones(n_obs, dtype=np.float64), theta])
    beta_null, ll_null = _fit_logistic(x_null, y, np.zeros(2, dtype=np.float64))

    cols: list[NDArray[np.float64]] = [x_null[:, 0], x_null[:, 1]]
    for g in range(1, n_groups):
        ind = (group_codes == g).astype(np.float64)
        cols.append(ind)
        cols.append(ind * theta)
    x_full = np.column_stack(cols)

    init_full = np.zeros(2 * n_groups, dtype=np.float64)
    init_full[:2] = beta_null
    _, ll_full = _fit_logistic(x_full, y, init_full)

    lr_stat = max(0.0, 2.0 * (ll_full - ll_null))
    df = 2 * (n_groups - 1)
    return float(chi2.sf(lr_stat, df=df))


def audit_dif(
    matrix: EvalMatrix,
    theta_eap: NDArray[np.float64],
    strata_fields: Sequence[str] = (
        "model_family",
        "quantization",
        "prompt_template_hash",
        "parser_version",
    ),
    min_group_size: int = 5,
    alpha: float = 0.05,
) -> DIFAuditResult:
    """Audit items for Differential Item Functioning across evaluation context strata.

    For each context field having at least two groups with ``>= min_group_size``
    checkpoints, fits nested logistic models ``y ~ 1 + theta`` vs
    ``y ~ 1 + theta + group + theta:group`` per observed item and controls
    false discovery rate via Benjamini-Hochberg across all executed tests.
    """
    if len(theta_eap) != matrix.n_checkpoints:
        raise ValueError(
            f"theta_eap length {len(theta_eap)} != n_checkpoints {matrix.n_checkpoints}"
        )

    theta_arr = np.asarray(theta_eap, dtype=np.float64)
    min_obs_per_group = max(2, min(min_group_size, 3))

    strata_audited: list[str] = []
    tests_run: list[tuple[int, str, float]] = []

    for field_name in strata_fields:
        labels = _extract_group_labels(matrix, field_name)
        counts = Counter(lbl for lbl in labels if lbl is not None)
        qualifying = sorted(g for g, cnt in counts.items() if cnt >= min_group_size)
        if len(qualifying) < 2:
            continue

        strata_audited.append(field_name)
        qualifying_set = set(qualifying)

        for j in range(matrix.n_items):
            obs_indices = [
                i
                for i, lbl in enumerate(labels)
                if lbl in qualifying_set and bool(matrix.mask[i, j])
            ]
            if not obs_indices:
                continue

            item_group_counts = Counter(labels[i] for i in obs_indices)
            active_groups = sorted(
                g
                for g, cnt in item_group_counts.items()
                if g is not None and cnt >= min_obs_per_group
            )
            if len(active_groups) < 2:
                continue

            group_to_code = {g: idx for idx, g in enumerate(active_groups)}
            filtered_pairs = [
                (i, lbl)
                for i in obs_indices
                if (lbl := labels[i]) is not None and lbl in group_to_code
            ]
            idx_arr = np.asarray([i for i, _ in filtered_pairs], dtype=np.intp)
            codes = np.asarray([group_to_code[lbl] for _, lbl in filtered_pairs], dtype=np.intp)
            y_j = matrix.responses[idx_arr, j].astype(np.float64)
            theta_j = theta_arr[idx_arr]

            p_val = _test_item_dif_lrt(y_j, theta_j, codes, len(active_groups))
            tests_run.append((j, field_name, p_val))

    best_per_item: dict[int, tuple[str, float, float]] = {}
    if tests_run:
        p_vals = np.asarray([t[2] for t in tests_run], dtype=np.float64)
        q_vals = benjamini_hochberg(p_vals)
        for (j, field_name, p_val), q_val_np in zip(tests_run, q_vals, strict=True):
            q_val = float(q_val_np)
            prev = best_per_item.get(j)
            if prev is None or (q_val, p_val) < (prev[2], prev[1]):
                best_per_item[j] = (field_name, p_val, q_val)

    item_results: dict[str, DIFItemResult] = {}
    for j, item_meta in enumerate(matrix.items):
        entry = best_per_item.get(j)
        if entry is None:
            item_results[item_meta.item_id] = DIFItemResult(
                item_id=item_meta.item_id,
                p_value=None,
                q_value=None,
                strata=None,
                flagged=False,
            )
        else:
            field_name, p_val, q_val = entry
            item_results[item_meta.item_id] = DIFItemResult(
                item_id=item_meta.item_id,
                p_value=p_val,
                q_value=q_val,
                strata=field_name,
                flagged=q_val < alpha,
            )

    return DIFAuditResult(strata_audited=strata_audited, item_results=item_results)
