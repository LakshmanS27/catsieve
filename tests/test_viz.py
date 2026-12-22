"""Smoke and output tests for catsieve.viz diagnostic plots."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from catsieve.cat import CallableEvaluator, CATEngine, SelectorConfig, StoppingConfig
from catsieve.irt.model import prob_2pl
from catsieve.types import (
    ItemBank,
    ItemCalibration,
    ItemDiagnostic,
    SieveReport,
    SieveStatus,
)
from catsieve.viz import plot_cat_trajectory, plot_sieve_map, plot_test_information


def _assert_valid_png(path: Path) -> None:
    assert path.exists()
    data = path.read_bytes()
    assert len(data) > 1000
    assert data[:8] == b"\x89PNG\r\n\x1a\n"


def _sample_bank_and_report() -> tuple[ItemBank, SieveReport, list[float], list[float]]:
    rng = np.random.default_rng(7)
    diagnostics: list[ItemDiagnostic] = []
    healthy_items: list[ItemCalibration] = []
    raw_a: list[float] = []
    raw_b: list[float] = []

    for i in range(40):
        a = float(rng.uniform(0.8, 2.2))
        b = float(rng.uniform(-2.5, 2.5))
        cal = ItemCalibration(
            item_id=f"h_{i:02d}",
            domain="math" if i % 2 == 0 else "code",
            subtask="default",
            discrimination=a,
            intercept=-a * b,
            difficulty=b,
            pass_rate=float(prob_2pl(0.0, a, b)),
            n_observed=50,
            peak_info=0.25 * (a**2),
        )
        healthy_items.append(cal)
        raw_a.append(a)
        raw_b.append(b)
        diagnostics.append(
            ItemDiagnostic(
                item_id=cal.item_id,
                status=SieveStatus.HEALTHY,
                flags=(SieveStatus.HEALTHY,),
                reason="ok",
                calibration=cal,
            )
        )

    flagged_specs: list[tuple[SieveStatus, float, float | None]] = [
        (SieveStatus.INVERTED_DISCRIMINATION, -0.8, 0.2),
        (SieveStatus.LOW_SIGNAL, 0.15, -0.4),
        (SieveStatus.CEILING_SATURATED, 1.1, -4.5),
        (SieveStatus.FLOOR_SATURATED, 1.2, 4.6),
        (SieveStatus.DIF_FLAGGED, 1.4, 0.6),
        (SieveStatus.INSUFFICIENT_SUPPORT, 0.0, None),
    ]
    for idx, (status, a, b) in enumerate(flagged_specs):
        cal = ItemCalibration(
            item_id=f"flag_{idx}",
            domain="math",
            subtask="default",
            discrimination=a,
            intercept=0.0 if b is None else -a * b,
            difficulty=b,
            pass_rate=0.5,
            n_observed=10,
        )
        if b is not None and a > 0:
            raw_a.append(a)
            raw_b.append(b)
        diagnostics.append(
            ItemDiagnostic(
                item_id=cal.item_id,
                status=status,
                flags=(status,),
                reason=status.value,
                calibration=cal,
            )
        )

    summary_counts: dict[str, int] = {}
    for d in diagnostics:
        summary_counts[d.status.value] = summary_counts.get(d.status.value, 0) + 1

    report = SieveReport(
        diagnostics=diagnostics,
        summary_counts=summary_counts,
        em_converged=True,
        em_iterations=12,
        log_posterior=-500.0,
    )
    bank = ItemBank(items=healthy_items)
    return bank, report, raw_a, raw_b


def test_plot_sieve_map_smoke(tmp_path: Path) -> None:
    _, report, _, _ = _sample_bank_and_report()
    out = tmp_path / "sieve_map.png"
    fig = plot_sieve_map(report, save_path=out)
    assert isinstance(fig, Figure)
    assert len(fig.axes) == 1
    assert fig.axes[0].get_xlabel() != ""
    assert fig.axes[0].get_ylabel() != ""
    assert fig.axes[0].get_legend() is not None
    _assert_valid_png(out)


def test_plot_test_information_smoke(tmp_path: Path) -> None:
    bank, _, raw_a, raw_b = _sample_bank_and_report()
    out = tmp_path / "tif.png"
    fig = plot_test_information(bank, raw_a=raw_a, raw_b=raw_b, save_path=out)
    assert isinstance(fig, Figure)
    ax = fig.axes[0]
    assert len(ax.lines) == 2
    assert ax.get_legend() is not None
    _assert_valid_png(out)

    # Without pre-sieve comparison
    fig_single = plot_test_information(bank)
    assert len(fig_single.axes[0].lines) == 1


def test_plot_cat_trajectory_smoke(tmp_path: Path) -> None:
    bank, _, _, _ = _sample_bank_and_report()
    rng = np.random.default_rng(19)
    true_theta = 0.6
    engine = CATEngine(
        bank=bank,
        selector_config=SelectorConfig(
            random_probe_rate=0.2,
            use_exposure_control=False,
            seed=19,
        ),
        stopping_config=StoppingConfig(se_threshold=0.05, min_items=20, max_items=25),
    )
    result = engine.run(
        CallableEvaluator(
            lambda item: bool(
                rng.random()
                < float(prob_2pl(true_theta, item.discrimination, item.difficulty or 0.0))
            )
        )
    )

    out = tmp_path / "cat_trajectory.png"
    fig = plot_cat_trajectory(result, true_theta=true_theta, save_path=out)
    assert isinstance(fig, Figure)
    assert fig.axes[0].get_legend() is not None
    _assert_valid_png(out)

    # Also verify plotting onto an existing Axes works cleanly
    ext_fig = Figure(figsize=(6, 4))
    FigureCanvasAgg(ext_fig)
    ext_ax = ext_fig.add_subplot(111)
    returned_fig = plot_cat_trajectory(result, ax=ext_ax)
    assert returned_fig is ext_fig
