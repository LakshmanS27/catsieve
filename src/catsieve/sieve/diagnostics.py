"""Item-level diagnostic metrics and Sieve classification logic."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from catsieve.irt.em import EMResult
from catsieve.sieve.dif import DIFAuditResult
from catsieve.types import EvalMatrix, ItemCalibration, ItemDiagnostic, SieveStatus

_STATUS_PRIORITY: tuple[SieveStatus, ...] = (
    SieveStatus.INSUFFICIENT_SUPPORT,
    SieveStatus.INVERTED_DISCRIMINATION,
    SieveStatus.CEILING_SATURATED,
    SieveStatus.FLOOR_SATURATED,
    SieveStatus.LOW_SIGNAL,
    SieveStatus.DIF_FLAGGED,
)


@dataclass(frozen=True)
class SieveConfig:
    """Thresholds and rules controlling 2PL IRT + DIF item sieving."""

    min_observed: int = 5
    a_inverted_max: float = 0.0
    a_low_min: float = 0.25
    floor_pass_rate: float = 0.02
    ceiling_pass_rate: float = 0.98
    max_abs_difficulty: float = 4.5
    dif_alpha: float = 0.05
    dif_min_strata_size: int = 5
    dif_strata_fields: tuple[str, ...] = (
        "model_family",
        "quantization",
        "prompt_template_hash",
        "parser_version",
    )


def compute_item_rest_correlations(matrix: EvalMatrix) -> list[float | None]:
    """Compute item-rest point-biserial correlation for each item under missingness.

    For each item ``j``, the rest score for checkpoint ``i`` is the accuracy on
    all *other* observed items for checkpoint ``i`` (excluding item ``j`` itself).
    Returns ``None`` when fewer than 3 checkpoints have valid rest scores or when
    either vector has zero variance.
    """
    m_counts = matrix.mask.sum(axis=1)
    m_passed = (matrix.responses * matrix.mask).sum(axis=1)
    correlations: list[float | None] = []

    for j in range(matrix.n_items):
        obs = matrix.mask[:, j]
        rest_count = m_counts - obs.astype(np.int64)
        valid = obs & (rest_count > 0)
        if int(np.sum(valid)) < 3:
            correlations.append(None)
            continue

        y_j = matrix.responses[valid, j].astype(np.float64)
        rest_pass = m_passed[valid] - matrix.responses[valid, j]
        rest_rate = rest_pass.astype(np.float64) / rest_count[valid].astype(np.float64)

        y_c = y_j - float(np.mean(y_j))
        r_c = rest_rate - float(np.mean(rest_rate))
        denom = float(np.sqrt(np.sum(y_c * y_c) * np.sum(r_c * r_c)))
        if denom < 1e-12:
            correlations.append(None)
            continue
        correlations.append(float(np.sum(y_c * r_c) / denom))

    return correlations


def _select_primary_status(flags: list[SieveStatus]) -> SieveStatus:
    for candidate in _STATUS_PRIORITY:
        if candidate in flags:
            return candidate
    return SieveStatus.HEALTHY


def diagnose_items(
    matrix: EvalMatrix,
    em_result: EMResult,
    config: SieveConfig | None = None,
    dif_audit: DIFAuditResult | None = None,
) -> list[ItemDiagnostic]:
    """Classify every benchmark item in ``matrix`` into an ``ItemDiagnostic``."""
    cfg = config if config is not None else SieveConfig()
    obs_counts = matrix.mask.sum(axis=0)
    pass_rates = matrix.item_pass_rates()
    item_rest = compute_item_rest_correlations(matrix)

    diagnostics: list[ItemDiagnostic] = []
    for j, item_meta in enumerate(matrix.items):
        n_obs = int(obs_counts[j])
        pass_rate = float(pass_rates[j]) if n_obs > 0 else 0.0
        a_j = float(em_result.a[j])
        d_j = float(em_result.d[j])
        b_j = em_result.b[j]
        se_a_j = float(em_result.se_a[j]) if np.isfinite(em_result.se_a[j]) else None
        se_d_j = float(em_result.se_d[j]) if np.isfinite(em_result.se_d[j]) else None
        peak_info = float(0.25 * (a_j**2)) if a_j > 0.0 and b_j is not None else 0.0

        calibration = ItemCalibration(
            item_id=item_meta.item_id,
            domain=item_meta.domain,
            subtask=item_meta.subtask,
            discrimination=a_j,
            intercept=d_j,
            difficulty=b_j,
            se_discrimination=se_a_j,
            se_intercept=se_d_j,
            pass_rate=pass_rate,
            n_observed=n_obs,
            point_biserial=item_rest[j],
            peak_info=peak_info,
        )

        dif_res = dif_audit.item_results.get(item_meta.item_id) if dif_audit is not None else None
        flags: list[SieveStatus] = []
        reasons: list[str] = []

        if n_obs < cfg.min_observed:
            flags.append(SieveStatus.INSUFFICIENT_SUPPORT)
            reasons.append(f"insufficient observations (n={n_obs} < {cfg.min_observed})")
        else:
            if a_j <= cfg.a_inverted_max:
                flags.append(SieveStatus.INVERTED_DISCRIMINATION)
                reasons.append(f"inverted discrimination (a={a_j:.3f} <= {cfg.a_inverted_max:.2f})")
            elif a_j < cfg.a_low_min:
                flags.append(SieveStatus.LOW_SIGNAL)
                reasons.append(f"low signal discrimination (a={a_j:.3f} < {cfg.a_low_min:.2f})")

            if pass_rate >= cfg.ceiling_pass_rate:
                flags.append(SieveStatus.CEILING_SATURATED)
                reasons.append(
                    f"ceiling saturated (pass_rate={pass_rate:.3f} >= {cfg.ceiling_pass_rate:.2f})"
                )
            elif a_j >= cfg.a_low_min and b_j is not None and b_j < -cfg.max_abs_difficulty:
                flags.append(SieveStatus.CEILING_SATURATED)
                reasons.append(
                    f"extreme easy difficulty (b={b_j:.2f} < -{cfg.max_abs_difficulty:.2f})"
                )

            if pass_rate <= cfg.floor_pass_rate:
                flags.append(SieveStatus.FLOOR_SATURATED)
                reasons.append(
                    f"floor saturated (pass_rate={pass_rate:.3f} <= {cfg.floor_pass_rate:.2f})"
                )
            elif a_j >= cfg.a_low_min and b_j is not None and b_j > cfg.max_abs_difficulty:
                flags.append(SieveStatus.FLOOR_SATURATED)
                reasons.append(
                    f"extreme hard difficulty (b={b_j:.2f} > {cfg.max_abs_difficulty:.2f})"
                )

            if dif_res is not None and dif_res.flagged:
                flags.append(SieveStatus.DIF_FLAGGED)
                reasons.append(
                    f"DIF detected across {dif_res.strata} (q={dif_res.q_value:.4g}, "
                    f"p={dif_res.p_value:.4g})"
                )

        status = _select_primary_status(flags)
        if status == SieveStatus.HEALTHY:
            b_str = f"{b_j:.2f}" if b_j is not None else "N/A"
            r_str = f"{item_rest[j]:.3f}" if item_rest[j] is not None else "N/A"
            reason = (
                f"healthy item (a={a_j:.3f}, b={b_str}, pass_rate={pass_rate:.3f}, r_pb={r_str})"
            )
        else:
            reason = "; ".join(reasons)

        diagnostics.append(
            ItemDiagnostic(
                item_id=item_meta.item_id,
                status=status,
                flags=tuple(flags),
                reason=reason,
                calibration=calibration,
                dif_p_value=dif_res.p_value if dif_res is not None else None,
                dif_q_value=dif_res.q_value if dif_res is not None else None,
                dif_strata=dif_res.strata if dif_res is not None else None,
            )
        )

    return diagnostics
