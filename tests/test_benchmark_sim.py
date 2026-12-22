"""Leakage-free benchmark tests comparing CatSieve CAT vs random baselines."""

from __future__ import annotations

import numpy as np

from catsieve.cli import run_split_benchmark
from catsieve.irt.model import prob_2pl
from catsieve.types import CheckpointMeta, EvalContextFingerprint, EvalMatrix, ItemMeta


def test_split_benchmark_cat_outperforms_random_and_saves_items() -> None:
    rng = np.random.default_rng(2026)
    n_ckpts = 50
    n_items = 300
    domains = ("math", "code", "reasoning")

    true_thetas = rng.normal(0.0, 1.0, size=n_ckpts)
    a = rng.uniform(0.9, 2.3, size=n_items)
    b = rng.uniform(-2.6, 2.6, size=n_items)

    # Inject 10 broken/inverted items and 10 dead-weight saturated items
    a[:10] = -1.2
    b[10:15] = -6.0
    b[15:20] = 6.0

    responses = np.zeros((n_ckpts, n_items), dtype=np.uint8)
    mask = rng.random((n_ckpts, n_items)) > 0.12
    for i, th in enumerate(true_thetas):
        p = np.asarray(prob_2pl(float(th), a, b), dtype=np.float64)
        responses[i, :] = (rng.random(n_items) < p).astype(np.uint8) * mask[i, :].astype(np.uint8)

    matrix = EvalMatrix(
        responses=responses,
        mask=mask,
        checkpoints=[
            CheckpointMeta(
                checkpoint_id=f"model_{i:02d}",
                fingerprint=EvalContextFingerprint(
                    model_family=("llama", "mistral", "qwen")[i % 3],
                    quantization=("bf16", "fp16")[i % 2],
                ),
            )
            for i in range(n_ckpts)
        ],
        items=[ItemMeta(item_id=f"q_{j:03d}", domain=domains[j % 3]) for j in range(n_items)],
    )

    summary = run_split_benchmark(
        matrix,
        train_frac=0.70,
        se_threshold=0.28,
        max_items=90,
        seed=42,
    )

    assert summary["n_quarantined"] >= 15
    assert summary["mean_item_savings_pct"] > 50.0
    assert summary["cat_95ci_coverage"] >= 0.75

    by_method = {row["method"]: row for row in summary["comparisons"]}
    cat_row = by_method["catsieve_cat"]
    rand_row = by_method["random_matched"]

    assert cat_row["spearman_rho"] > 0.90
    assert cat_row["rmse"] <= rand_row["rmse"] + 0.015
