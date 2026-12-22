"""Tests for catsieve.sieve diagnostics, DIF audit, and two-pass Sieve pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from catsieve.irt import EMConfig, prob_2pl
from catsieve.sieve import (
    SieveConfig,
    benjamini_hochberg,
    compute_item_rest_correlations,
    run_sieve,
)
from catsieve.types import (
    CheckpointMeta,
    EvalContextFingerprint,
    EvalMatrix,
    ItemBank,
    ItemMeta,
    SieveStatus,
)


def test_benjamini_hochberg_exact() -> None:
    p = np.array([0.001, 0.04, 0.03, 0.50])
    q = benjamini_hochberg(p)
    # Sorted: 0.001 (r=1 -> 0.004), 0.03 (r=2 -> 0.06), 0.04 (r=3 -> 0.05333), 0.5 (r=4 -> 0.5)
    # Monotone min from right: [0.004, 0.053333..., 0.053333..., 0.5]
    expected = np.array([0.004, 0.04 * 4.0 / 3.0, 0.04 * 4.0 / 3.0, 0.50])
    np.testing.assert_allclose(q, expected, rtol=1e-12)
    assert benjamini_hochberg([]).size == 0


def test_item_rest_correlation_excludes_self_and_handles_missingness() -> None:
    # 6 checkpoints, 3 items:
    # item 0 matches checkpoint rest accuracy positively
    # item 1 is inverted relative to items 0 & 2
    responses = np.array(
        [
            [0, 1, 0],
            [0, 1, 0],
            [0, 1, 0],
            [1, 0, 1],
            [1, 0, 1],
            [1, 0, 1],
        ],
        dtype=np.uint8,
    )
    mask = np.ones_like(responses, dtype=bool)
    mask[0, 2] = False  # introduce missingness on item 2 for ckpt 0

    matrix = EvalMatrix(
        responses=responses,
        mask=mask,
        checkpoints=[CheckpointMeta(f"c{i}") for i in range(6)],
        items=[ItemMeta(f"i{j}") for j in range(3)],
    )
    r_pb = compute_item_rest_correlations(matrix)
    assert r_pb[0] is not None and r_pb[0] < 0.0  # rest includes inverted item 1
    # Verify exact item-rest calculation for item 0 manually:
    # ckpts 1..5 have rest_count=2, ckpt 0 has rest_count=1 (item 1 only)
    # rest rates for item 0: [1.0, 0.5, 0.5, 0.5, 0.5, 0.5] -> std > 0, y=[0,0,0,1,1,1]
    y0 = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
    rest0 = np.array([1.0, 0.5, 0.5, 0.5, 0.5, 0.5])
    expected_r0 = float(np.corrcoef(y0, rest0)[0, 1])
    assert r_pb[0] is not None
    assert np.isclose(r_pb[0], expected_r0, atol=1e-12)


def test_sieve_detects_all_injected_defects_and_builds_item_bank(tmp_path: Path) -> None:
    rng = np.random.default_rng(2025)
    n_ckpt = 300
    theta_true = rng.normal(0.0, 1.0, size=n_ckpt)

    # Half llama, half qwen; orthogonal quantization strata
    checkpoints: list[CheckpointMeta] = []
    families = ["llama" if i < n_ckpt // 2 else "qwen" for i in range(n_ckpt)]
    quants = ["fp16" if i % 2 == 0 else "int4" for i in range(n_ckpt)]
    for i in range(n_ckpt):
        checkpoints.append(
            CheckpointMeta(
                checkpoint_id=f"model_{i}",
                fingerprint=EvalContextFingerprint(
                    model_family=families[i],
                    quantization=quants[i],
                ),
            )
        )

    n_healthy = 55
    n_neg = 3
    n_ceil = 3
    n_floor = 3
    n_low = 3
    n_insuff = 3
    n_dif = 3
    n_total = n_healthy + n_neg + n_ceil + n_floor + n_low + n_insuff + n_dif

    items: list[ItemMeta] = []
    responses = np.zeros((n_ckpt, n_total), dtype=np.uint8)
    mask = rng.random(size=(n_ckpt, n_total)) >= 0.15

    idx = 0
    healthy_ids: set[str] = set()
    neg_ids: set[str] = set()
    ceil_ids: set[str] = set()
    floor_ids: set[str] = set()
    low_ids: set[str] = set()
    insuff_ids: set[str] = set()
    dif_ids: set[str] = set()

    # 1. Healthy items
    for k in range(n_healthy):
        item_id = f"healthy_{k}"
        healthy_ids.add(item_id)
        items.append(ItemMeta(item_id=item_id, domain="math" if k % 2 == 0 else "code"))
        a_j = float(rng.uniform(0.8, 2.0))
        b_j = float(rng.uniform(-1.5, 1.5))
        p = np.asarray(prob_2pl(theta_true, a_j, b_j))
        responses[:, idx] = (rng.random(n_ckpt) < p).astype(np.uint8)
        idx += 1

    # 2. Inverted discrimination (a = -1.2)
    for k in range(n_neg):
        item_id = f"neg_{k}"
        neg_ids.add(item_id)
        items.append(ItemMeta(item_id=item_id, domain="math"))
        p = np.asarray(prob_2pl(theta_true, -1.2, 0.0))
        responses[:, idx] = (rng.random(n_ckpt) < p).astype(np.uint8)
        idx += 1

    # 3. Ceiling saturated (p = 1.0)
    for k in range(n_ceil):
        item_id = f"ceil_{k}"
        ceil_ids.add(item_id)
        items.append(ItemMeta(item_id=item_id, domain="math"))
        responses[:, idx] = 1
        idx += 1

    # 4. Floor saturated (p = 0.0)
    for k in range(n_floor):
        item_id = f"floor_{k}"
        floor_ids.add(item_id)
        items.append(ItemMeta(item_id=item_id, domain="code"))
        responses[:, idx] = 0
        idx += 1

    # 5. Low signal (a = 0.05)
    for k in range(n_low):
        item_id = f"low_{k}"
        low_ids.add(item_id)
        items.append(ItemMeta(item_id=item_id, domain="code"))
        p = np.asarray(prob_2pl(theta_true, 0.05, 0.0))
        responses[:, idx] = (rng.random(n_ckpt) < p).astype(np.uint8)
        idx += 1

    # 6. Insufficient support (only 3 observations)
    for k in range(n_insuff):
        item_id = f"insuff_{k}"
        insuff_ids.add(item_id)
        items.append(ItemMeta(item_id=item_id, domain="math"))
        mask[:, idx] = False
        mask[:3, idx] = True
        responses[:3, idx] = np.array([0, 1, 1], dtype=np.uint8)
        idx += 1

    # 7. DIF items: large difficulty shift across model_family (b=-1.5 for llama, +1.5 for qwen)
    for k in range(n_dif):
        item_id = f"dif_{k}"
        dif_ids.add(item_id)
        items.append(ItemMeta(item_id=item_id, domain="code"))
        b_vec = np.where(np.array(families) == "llama", -1.5, 1.5)
        p = np.asarray(prob_2pl(theta_true, 1.6, b_vec))
        responses[:, idx] = (rng.random(n_ckpt) < p).astype(np.uint8)
        idx += 1

    responses = np.where(mask, responses, 0).astype(np.uint8)
    matrix = EvalMatrix(responses=responses, mask=mask, checkpoints=checkpoints, items=items)

    report, bank = run_sieve(
        matrix,
        em_config=EMConfig(n_quadrature=41, max_iter=150, tol=1e-4),
        sieve_config=SieveConfig(),
        refit_clean=True,
    )

    by_id = {d.item_id: d for d in report.diagnostics}
    assert "model_family" in report.context_strata_audited
    assert "quantization" in report.context_strata_audited
    assert report.em_converged

    for iid in neg_ids:
        assert by_id[iid].status == SieveStatus.INVERTED_DISCRIMINATION
    for iid in ceil_ids:
        assert by_id[iid].status == SieveStatus.CEILING_SATURATED
    for iid in floor_ids:
        assert by_id[iid].status == SieveStatus.FLOOR_SATURATED
    for iid in low_ids:
        assert by_id[iid].status == SieveStatus.LOW_SIGNAL
    for iid in insuff_ids:
        assert by_id[iid].status == SieveStatus.INSUFFICIENT_SUPPORT
    for iid in dif_ids:
        assert by_id[iid].status == SieveStatus.DIF_FLAGGED
        assert by_id[iid].dif_strata == "model_family"
        assert by_id[iid].dif_q_value is not None and by_id[iid].dif_q_value < 0.05

    healthy_recovered = {iid for iid in healthy_ids if by_id[iid].status == SieveStatus.HEALTHY}
    assert len(healthy_recovered) >= int(0.9 * n_healthy)

    # Active ItemBank validation & serialization
    assert bank.n_items == len(report.healthy_item_ids)
    assert set(bank.quarantined_ids) == set(report.flagged_item_ids)
    assert set(bank.checkpoint_thetas.keys()) == {c.checkpoint_id for c in checkpoints}
    assert np.all(bank.a_array >= 0.05)
    assert np.all(np.isfinite(bank.b_array))
    for cal in bank.items:
        assert cal.peak_info > 0.0

    # Serialization sanity checks
    md = report.to_markdown()
    assert "CatSieve Item Diagnostic Report" in md
    assert len(report.to_json()) > 0

    bank_path = tmp_path / "bank.json"
    bank.save_json(bank_path)
    loaded = ItemBank.load_json(bank_path)
    assert loaded.n_items == bank.n_items
    assert loaded.quarantined_ids == bank.quarantined_ids
