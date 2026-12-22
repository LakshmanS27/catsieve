"""Unit and statistical integration tests for catsieve.cat."""

from __future__ import annotations

import numpy as np
import pytest

from catsieve.cat import (
    CallableEvaluator,
    CATEngine,
    EAPThetaEstimator,
    LaplaceThetaEstimator,
    MatrixReplayEvaluator,
    SelectorConfig,
    StoppingConfig,
    StoppingCriterion,
    calibrate_sympson_hetter,
)
from catsieve.irt.model import prob_2pl, projected_bank_accuracy
from catsieve.types import CheckpointMeta, EvalMatrix, ItemBank, ItemCalibration, ItemMeta


def _make_bank(
    n_per_domain: int = 60,
    domains: tuple[str, ...] = ("math", "code", "reasoning"),
    seed: int = 123,
) -> ItemBank:
    rng = np.random.default_rng(seed)
    items: list[ItemCalibration] = []
    for dom in domains:
        a_vals = rng.uniform(0.9, 2.2, size=n_per_domain)
        b_vals = rng.uniform(-2.8, 2.8, size=n_per_domain)
        for i in range(n_per_domain):
            a = float(a_vals[i])
            b = float(b_vals[i])
            items.append(
                ItemCalibration(
                    item_id=f"{dom}_{i:03d}",
                    domain=dom,
                    subtask="default",
                    discrimination=a,
                    intercept=-a * b,
                    difficulty=b,
                    pass_rate=float(prob_2pl(0.0, a, b)),
                    n_observed=100,
                    peak_info=0.25 * (a**2),
                )
            )
    return ItemBank(items=items, prior_mean=0.0, prior_std=1.0)


def _sim_evaluator(theta_true: float, rng: np.random.Generator) -> CallableEvaluator:
    def _eval(item: ItemCalibration) -> bool:
        assert item.difficulty is not None
        p = float(prob_2pl(theta_true, item.discrimination, item.difficulty))
        return bool(rng.random() < p)

    return CallableEvaluator(_eval)


def test_laplace_vs_eap_agreement() -> None:
    laplace = LaplaceThetaEstimator(prior_mean=0.0, prior_std=1.0)
    eap = EAPThetaEstimator(prior_mean=0.0, prior_std=1.0, n_quadrature=61)

    assert laplace.estimate([], [], []) == (0.0, 1.0)
    assert eap.estimate([], [], []) == (0.0, 1.0)

    rng = np.random.default_rng(77)
    a = rng.uniform(0.8, 2.2, size=30)
    b = rng.uniform(-2.5, 2.5, size=30)

    for theta_true in (-1.5, 0.0, 1.5):
        probs = np.asarray(prob_2pl(theta_true, a, b), dtype=np.float64)
        y = (rng.random(30) < probs).astype(np.int64)
        th_lap, se_lap = laplace.estimate(a, b, y)
        th_eap, se_eap = eap.estimate(a, b, y)
        assert abs(th_lap - th_eap) < 0.15
        assert abs(se_lap - se_eap) < 0.05

    # Extreme all-pass pattern stays finite and respects bounds
    th_ext, se_ext = laplace.estimate(np.full(10, 2.0), np.full(10, 3.0), np.ones(10))
    assert -6.0 <= th_ext <= 6.0
    assert np.isfinite(se_ext) and se_ext > 0.0


def test_empirical_95_coverage_across_100_examinees() -> None:
    bank = _make_bank(n_per_domain=80, seed=101)
    rng = np.random.default_rng(2024)
    true_thetas = rng.normal(0.0, 1.0, size=100)

    engine = CATEngine(
        bank=bank,
        selector_config=SelectorConfig(
            random_probe_rate=0.05,
            top_k_randomesque=3,
            use_exposure_control=False,
            seed=2024,
        ),
        stopping_config=StoppingConfig(se_threshold=0.22, min_items=10, max_items=80),
        estimator_mode="laplace",
    )

    covered_theta = 0
    covered_acc = 0
    abs_errors: list[float] = []
    a_bank = bank.a_array
    b_bank = bank.b_array

    for theta_true in true_thetas:
        res = engine.run(_sim_evaluator(float(theta_true), rng))
        if abs(res.theta - float(theta_true)) <= 1.96 * res.se:
            covered_theta += 1
        true_acc, _, _ = projected_bank_accuracy(float(theta_true), a_bank, b_bank)
        if res.projected_ci_low <= true_acc <= res.projected_ci_high:
            covered_acc += 1
        abs_errors.append(abs(res.theta - float(theta_true)))

    coverage = covered_theta / 100.0
    assert 0.88 <= coverage <= 1.0, f"Unexpected 95% CI coverage: {coverage:.2f}"
    assert covered_acc == covered_theta
    assert float(np.mean(abs_errors)) < 0.25


def test_domain_stratification_balance_and_stratified_stopping() -> None:
    bank = _make_bank(n_per_domain=50, domains=("math", "code", "reasoning"), seed=11)
    rng = np.random.default_rng(11)

    # Balanced default weights
    engine_bal = CATEngine(
        bank=bank,
        selector_config=SelectorConfig(
            random_probe_rate=0.0,
            use_exposure_control=False,
            seed=11,
        ),
        stopping_config=StoppingConfig(se_threshold=0.01, min_items=30, max_items=30),
    )
    res_bal = engine_bal.run(_sim_evaluator(0.3, rng))
    counts_bal = [est.n_items for est in res_bal.domain_estimates.values()]
    assert sum(counts_bal) == 30
    assert all(9 <= c <= 11 for c in counts_bal)

    # Custom domain weights
    engine_weighted = CATEngine(
        bank=bank,
        selector_config=SelectorConfig(
            domain_weights={"math": 0.6, "code": 0.3, "reasoning": 0.1},
            random_probe_rate=0.0,
            use_exposure_control=False,
            seed=12,
        ),
        stopping_config=StoppingConfig(se_threshold=0.01, min_items=40, max_items=40),
    )
    res_w = engine_weighted.run(_sim_evaluator(-0.2, rng))
    assert (
        res_w.domain_estimates["math"].n_items
        > res_w.domain_estimates["code"].n_items
        > res_w.domain_estimates["reasoning"].n_items
    )

    # Stratified stopping criterion
    engine_strat = CATEngine(
        bank=bank,
        selector_config=SelectorConfig(
            random_probe_rate=0.0,
            use_exposure_control=False,
            seed=13,
        ),
        stopping_config=StoppingConfig(
            se_threshold=0.22,
            domain_se_threshold=0.38,
            min_items=10,
            max_items=120,
        ),
    )
    res_strat = engine_strat.run(_sim_evaluator(0.1, rng))
    assert res_strat.stopped_reason == "stratified_se_threshold_reached"
    assert res_strat.se <= 0.22
    assert all(d.se <= 0.38 for d in res_strat.domain_estimates.values())


def test_sympson_hetter_exposure_reduction() -> None:
    bank = _make_bank(n_per_domain=70, domains=("math", "code", "reasoning"), seed=55)
    sim_rng = np.random.default_rng(55)
    eval_thetas = sim_rng.normal(0.0, 1.0, size=200)

    def _measure_max_exposure(test_bank: ItemBank, use_control: bool, seed: int) -> float:
        eng = CATEngine(
            bank=test_bank,
            selector_config=SelectorConfig(
                random_probe_rate=0.05,
                top_k_randomesque=3,
                use_exposure_control=use_control,
                seed=seed,
            ),
            stopping_config=StoppingConfig(se_threshold=0.01, min_items=25, max_items=25),
        )
        counts: dict[str, int] = {it.item_id: 0 for it in test_bank.items}
        local_rng = np.random.default_rng(seed + 100)
        for th in eval_thetas:
            res = eng.run(_sim_evaluator(float(th), local_rng))
            for step in res.trace:
                counts[step.item_id] += 1
        return max(counts.values()) / float(len(eval_thetas))

    raw_max_exp = _measure_max_exposure(bank, use_control=False, seed=10)
    calibrated = calibrate_sympson_hetter(
        bank,
        max_exposure_rate=0.25,
        n_examinees=250,
        max_items=25,
        n_iters=6,
        seed=42,
    )
    cal_max_exp = _measure_max_exposure(calibrated, use_control=True, seed=20)

    assert any(it.exposure_prob < 1.0 for it in calibrated.items)
    assert cal_max_exp < raw_max_exp * 0.65, (
        f"Expected Sympson-Hetter to reduce max exposure: raw={raw_max_exp:.3f}, "
        f"cal={cal_max_exp:.3f}"
    )


def test_random_probe_flag_tracking() -> None:
    bank = _make_bank(n_per_domain=30, domains=("math", "code"), seed=33)
    rng = np.random.default_rng(33)
    engine = CATEngine(
        bank=bank,
        selector_config=SelectorConfig(
            random_probe_rate=0.25,
            use_exposure_control=False,
            seed=99,
        ),
        stopping_config=StoppingConfig(se_threshold=0.01, min_items=40, max_items=40),
    )
    res = engine.run(_sim_evaluator(0.0, rng))
    assert res.n_items_administered == 40
    assert res.trace[0].is_random_probe is False
    n_probes = sum(1 for s in res.trace if s.is_random_probe)
    assert 0 < n_probes < 40


def test_early_stopping_and_stopping_criterion_reasons() -> None:
    crit = StoppingCriterion(
        StoppingConfig(se_threshold=0.20, domain_se_threshold=None, min_items=10, max_items=50)
    )
    assert crit.should_stop(5, 0.15, {}, 40) is None
    assert crit.should_stop(10, 0.25, {}, 40) is None
    assert crit.should_stop(10, 0.20, {}, 40) == "se_threshold_reached"
    assert crit.should_stop(50, 0.30, {}, 10) == "max_items_reached"
    assert crit.should_stop(8, 0.40, {}, 0) == "bank_exhausted"

    strat_crit = StoppingCriterion(
        StoppingConfig(se_threshold=0.20, domain_se_threshold=0.30, min_items=10, max_items=50)
    )
    assert strat_crit.should_stop(15, 0.18, {"a": 0.25, "b": 0.35}, 20) is None
    assert (
        strat_crit.should_stop(15, 0.18, {"a": 0.25, "b": 0.29}, 20)
        == "stratified_se_threshold_reached"
    )

    bank = _make_bank(n_per_domain=60, domains=("math", "code", "reasoning"), seed=88)
    rng = np.random.default_rng(88)
    engine = CATEngine(
        bank=bank,
        selector_config=SelectorConfig(use_exposure_control=False, seed=88),
        stopping_config=StoppingConfig(se_threshold=0.22, min_items=10, max_items=150),
        estimator_mode="eap",
    )
    res = engine.run(_sim_evaluator(0.4, rng))
    assert res.stopped_reason == "se_threshold_reached"
    assert res.n_items_administered < int(0.4 * bank.n_items)
    assert "theta=" in res.summary()


def test_matrix_replay_evaluator_with_missingness() -> None:
    bank = _make_bank(n_per_domain=30, domains=("math", "code"), seed=44)
    rng = np.random.default_rng(44)

    n_ckpts = 4
    n_items = bank.n_items
    true_thetas = [-1.2, -0.3, 0.5, 1.4]
    responses = np.zeros((n_ckpts, n_items), dtype=np.uint8)
    mask = rng.random((n_ckpts, n_items)) > 0.40  # ~40% missingness

    a_arr = bank.a_array
    b_arr = bank.b_array
    for r, th in enumerate(true_thetas):
        probs = np.asarray(prob_2pl(th, a_arr, b_arr), dtype=np.float64)
        draws = (rng.random(n_items) < probs).astype(np.uint8)
        responses[r, :] = draws * mask[r, :].astype(np.uint8)

    matrix = EvalMatrix(
        responses=responses,
        mask=mask,
        checkpoints=[CheckpointMeta(checkpoint_id=f"ckpt_{i}") for i in range(n_ckpts)],
        items=[ItemMeta(item_id=it.item_id, domain=it.domain) for it in bank.items],
    )

    ev_skip = MatrixReplayEvaluator(matrix, checkpoint_idx=0, skip_missing=True)
    assert len(ev_skip.available_item_ids) == int(mask[0].sum())

    # Direct evaluation of an unmasked item fails cleanly with KeyError
    missing_idx = int(np.where(~mask[0])[0][0])
    ev_strict = MatrixReplayEvaluator(matrix, checkpoint_idx=0, skip_missing=False)
    with pytest.raises(KeyError):
        ev_strict.evaluate_item(bank.items[missing_idx])

    engine = CATEngine(
        bank=bank,
        selector_config=SelectorConfig(use_exposure_control=False, seed=44),
        stopping_config=StoppingConfig(se_threshold=0.28, min_items=8, max_items=40),
    )
    results = engine.evaluate_matrix(matrix)
    assert len(results) == n_ckpts

    id_to_col = {it.item_id: i for i, it in enumerate(matrix.items)}
    for ckpt_idx, res in enumerate(results):
        assert res.n_items_administered > 0
        for step in res.trace:
            col = id_to_col[step.item_id]
            assert bool(matrix.mask[ckpt_idx, col])
            assert step.response == int(matrix.responses[ckpt_idx, col])
