"""End-to-end two-pass Sieve pipeline producing SieveReport and calibrated ItemBank."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace

import numpy as np

from catsieve.irt.em import EMCalibrator, EMConfig
from catsieve.irt.model import fisher_info_2pl
from catsieve.sieve.diagnostics import (
    SieveConfig,
    compute_item_rest_correlations,
    diagnose_items,
)
from catsieve.sieve.dif import audit_dif
from catsieve.types import EvalMatrix, ItemBank, ItemCalibration, SieveReport, SieveStatus


def run_sieve(
    matrix: EvalMatrix,
    em_config: EMConfig | None = None,
    sieve_config: SieveConfig | None = None,
    refit_clean: bool = True,
) -> tuple[SieveReport, ItemBank]:
    """Run two-pass 2PL IRT calibration and item sieving on an ``EvalMatrix``.

    Pass 1 fits an unconstrained 2PL EM model (``positive_a_only=False``) so
    negative-discrimination and low-signal items are detected cleanly, audits
    DIF across context strata, and builds ``SieveReport``.
    Pass 2 (when ``refit_clean=True`` and healthy items exist) subsets the
    matrix to healthy items and refits with ``positive_a_only=True`` (``a >= 0.05``)
    to construct the calibrated active ``ItemBank``.
    """
    s_cfg = sieve_config if sieve_config is not None else SieveConfig()
    base_em = em_config if em_config is not None else EMConfig(positive_a_only=False)

    pass1_bounds = (-4.0, 8.0) if base_em.positive_a_only else base_em.a_bounds
    pass1_cfg = replace(base_em, positive_a_only=False, a_bounds=pass1_bounds)
    em_pass1 = EMCalibrator(pass1_cfg).fit(matrix)

    dif_audit = audit_dif(
        matrix,
        em_pass1.theta_eap,
        strata_fields=s_cfg.dif_strata_fields,
        min_group_size=s_cfg.dif_min_strata_size,
        alpha=s_cfg.dif_alpha,
    )
    diagnostics = diagnose_items(matrix, em_pass1, config=s_cfg, dif_audit=dif_audit)
    summary_counts = dict(Counter(d.status.value for d in diagnostics))

    report = SieveReport(
        diagnostics=diagnostics,
        summary_counts=summary_counts,
        em_converged=em_pass1.converged,
        em_iterations=em_pass1.n_iter,
        log_posterior=em_pass1.log_posterior,
        context_strata_audited=dif_audit.strata_audited,
    )

    healthy_indices = [
        idx for idx, diag in enumerate(diagnostics) if diag.status == SieveStatus.HEALTHY
    ]
    quarantined_ids = [
        diag.item_id for diag in diagnostics if diag.status != SieveStatus.HEALTHY
    ]

    bank_items: list[ItemCalibration] = []
    checkpoint_thetas: dict[str, float]
    refitted = False

    if refit_clean and healthy_indices:
        clean_matrix = matrix.subset_items(healthy_indices)
        upper_a = max(pass1_bounds[1] if pass1_bounds is not None else 8.0, 0.05)
        pass2_cfg = replace(base_em, positive_a_only=True, a_bounds=(0.05, upper_a))
        em_pass2 = EMCalibrator(pass2_cfg).fit(clean_matrix)

        clean_obs = clean_matrix.mask.sum(axis=0)
        clean_rates = clean_matrix.item_pass_rates()
        clean_r_pb = compute_item_rest_correlations(clean_matrix)

        for k, item_meta in enumerate(clean_matrix.items):
            a_k = float(em_pass2.a[k])
            d_k = float(em_pass2.d[k])
            b_k = em_pass2.b[k]
            if b_k is None:
                b_k = float(-d_k / a_k)
            se_a_k = float(em_pass2.se_a[k]) if np.isfinite(em_pass2.se_a[k]) else None
            se_d_k = float(em_pass2.se_d[k]) if np.isfinite(em_pass2.se_d[k]) else None
            peak_info = float(fisher_info_2pl(b_k, a_k, b_k))
            n_obs_k = int(clean_obs[k])
            pass_rate_k = float(clean_rates[k]) if n_obs_k > 0 else 0.0

            bank_items.append(
                ItemCalibration(
                    item_id=item_meta.item_id,
                    domain=item_meta.domain,
                    subtask=item_meta.subtask,
                    discrimination=a_k,
                    intercept=d_k,
                    difficulty=b_k,
                    se_discrimination=se_a_k,
                    se_intercept=se_d_k,
                    pass_rate=pass_rate_k,
                    n_observed=n_obs_k,
                    point_biserial=clean_r_pb[k],
                    peak_info=peak_info,
                )
            )

        checkpoint_thetas = {
            ckpt.checkpoint_id: float(em_pass2.theta_eap[i])
            for i, ckpt in enumerate(clean_matrix.checkpoints)
        }
        refitted = True
    else:
        for idx in healthy_indices:
            cal = diagnostics[idx].calibration
            if cal.difficulty is not None and cal.discrimination > 0.0:
                bank_items.append(cal)
        checkpoint_thetas = {
            ckpt.checkpoint_id: float(em_pass1.theta_eap[i])
            for i, ckpt in enumerate(matrix.checkpoints)
        }

    bank = ItemBank(
        items=bank_items,
        quarantined_ids=quarantined_ids,
        checkpoint_thetas=checkpoint_thetas,
        prior_mean=0.0,
        prior_std=1.0,
        metadata={
            "refitted_on_clean": refitted,
            "n_total_items": matrix.n_items,
            "n_healthy_items": len(bank_items),
            "n_quarantined_items": len(quarantined_ids),
        },
    )
    return report, bank
