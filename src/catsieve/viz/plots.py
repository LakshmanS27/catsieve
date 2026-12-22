"""Accessible, Agg-safe diagnostic Matplotlib plots for CatSieve."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from numpy.typing import ArrayLike, NDArray

from catsieve.irt.model import test_info_2pl
from catsieve.types import CATResult, ItemBank, SieveReport, SieveStatus

OKABE_ITO_PALETTE: dict[str, str] = {
    "orange": "#E69F00",
    "sky_blue": "#56B4E9",
    "bluish_green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "reddish_purple": "#CC79A7",
    "grey": "#666666",
}

_STATUS_STYLES: dict[SieveStatus, tuple[str, str, str]] = {
    SieveStatus.HEALTHY: (OKABE_ITO_PALETTE["bluish_green"], "o", "Healthy"),
    SieveStatus.INVERTED_DISCRIMINATION: (
        OKABE_ITO_PALETTE["vermilion"],
        "X",
        "Inverted Discrimination",
    ),
    SieveStatus.LOW_SIGNAL: (OKABE_ITO_PALETTE["orange"], "s", "Low Signal"),
    SieveStatus.CEILING_SATURATED: (OKABE_ITO_PALETTE["sky_blue"], "^", "Ceiling Saturated"),
    SieveStatus.FLOOR_SATURATED: (OKABE_ITO_PALETTE["blue"], "v", "Floor Saturated"),
    SieveStatus.DIF_FLAGGED: (OKABE_ITO_PALETTE["reddish_purple"], "D", "DIF Flagged"),
    SieveStatus.INSUFFICIENT_SUPPORT: (OKABE_ITO_PALETTE["grey"], "P", "Insufficient Support"),
}


def _prepare_axes(
    ax: Axes | None,
    figsize: tuple[float, float] = (8.0, 5.0),
) -> tuple[Figure, Axes]:
    if ax is None:
        fig = Figure(figsize=figsize, dpi=150)
        FigureCanvasAgg(fig)
        return fig, fig.add_subplot(111)
    maybe_fig = ax.get_figure()
    if not isinstance(maybe_fig, Figure):
        raise ValueError("Provided Axes is not attached to a Matplotlib Figure")
    if maybe_fig.canvas is None:
        FigureCanvasAgg(maybe_fig)
    return maybe_fig, ax


def _finalize_plot(
    fig: Figure,
    ax: Axes,
    xlabel: str,
    ylabel: str,
    title: str,
    save_path: str | Path | None,
) -> Figure:
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.25, linestyle=":")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    handles, _ = ax.get_legend_handles_labels()
    if handles:
        ax.legend(frameon=True, fontsize=9, loc="best")
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")
    return fig


def plot_sieve_map(
    report: SieveReport,
    ax: Axes | None = None,
    save_path: str | Path | None = None,
) -> Figure:
    """Plot item difficulty ``b`` vs discrimination ``a`` colored by Sieve diagnostic status."""
    fig, target_ax = _prepare_axes(ax, figsize=(8.5, 5.5))

    by_status: dict[SieveStatus, tuple[list[float], list[float]]] = {}
    for diag in report.diagnostics:
        b = diag.calibration.difficulty
        a = diag.calibration.discrimination
        if b is None or not (np.isfinite(b) and np.isfinite(a)):
            continue
        xs, ys = by_status.setdefault(diag.status, ([], []))
        xs.append(float(b))
        ys.append(float(a))

    target_ax.axhline(
        0.0,
        color="#333333",
        linestyle="--",
        linewidth=1.0,
        alpha=0.7,
        label="a = 0 (no signal)",
    )

    for status, (color, marker, label) in _STATUS_STYLES.items():
        if status not in by_status:
            continue
        xs, ys = by_status[status]
        is_healthy = status == SieveStatus.HEALTHY
        target_ax.scatter(
            xs,
            ys,
            c=color,
            marker=marker,
            s=36 if is_healthy else 60,
            alpha=0.70 if is_healthy else 0.92,
            edgecolors="none" if is_healthy else "#111111",
            linewidths=0.0 if is_healthy else 0.6,
            zorder=2 if is_healthy else 3,
            label=f"{label} (n={len(xs)})",
        )

    return _finalize_plot(
        fig=fig,
        ax=target_ax,
        xlabel="Item Difficulty (b)",
        ylabel="Item Discrimination (a)",
        title="CatSieve Item Diagnostic Map",
        save_path=save_path,
    )


def plot_test_information(
    bank: ItemBank,
    raw_a: Sequence[float] | ArrayLike | None = None,
    raw_b: Sequence[float] | ArrayLike | None = None,
    ax: Axes | None = None,
    save_path: str | Path | None = None,
) -> Figure:
    """Plot the 2PL Test Information Function over ``theta in [-4, 4]``."""
    fig, target_ax = _prepare_axes(ax, figsize=(8.0, 5.0))
    thetas: NDArray[np.float64] = np.linspace(-4.0, 4.0, 201, dtype=np.float64)

    post_tif = (
        np.asarray(test_info_2pl(thetas, bank.a_array, bank.b_array), dtype=np.float64)
        if bank.n_items > 0
        else np.zeros_like(thetas)
    )
    target_ax.plot(
        thetas,
        post_tif,
        color=OKABE_ITO_PALETTE["blue"],
        linewidth=2.2,
        marker="o",
        markersize=4,
        markevery=20,
        label=f"Post-Sieve Bank (n={bank.n_items})",
    )
    target_ax.fill_between(
        thetas,
        0.0,
        post_tif,
        color=OKABE_ITO_PALETTE["sky_blue"],
        alpha=0.18,
    )

    if raw_a is not None and raw_b is not None:
        raw_a_arr = np.asarray(raw_a, dtype=np.float64)
        raw_b_arr = np.asarray(raw_b, dtype=np.float64)
        if raw_a_arr.shape != raw_b_arr.shape or raw_a_arr.ndim != 1:
            raise ValueError("raw_a and raw_b must be 1D sequences of equal length")
        valid = np.isfinite(raw_a_arr) & np.isfinite(raw_b_arr)
        a_fin = raw_a_arr[valid]
        b_fin = raw_b_arr[valid]
        pre_tif = (
            np.asarray(test_info_2pl(thetas, a_fin, b_fin), dtype=np.float64)
            if a_fin.size > 0
            else np.zeros_like(thetas)
        )
        target_ax.plot(
            thetas,
            pre_tif,
            color=OKABE_ITO_PALETTE["vermilion"],
            linewidth=1.8,
            linestyle="--",
            marker="s",
            markersize=4,
            markevery=25,
            label=f"Pre-Sieve Raw (n={a_fin.size})",
        )

    return _finalize_plot(
        fig=fig,
        ax=target_ax,
        xlabel="Latent Capability (theta)",
        ylabel="Test Information I(theta)",
        title="2PL Test Information Function",
        save_path=save_path,
    )


def plot_cat_trajectory(
    result: CATResult,
    true_theta: float | None = None,
    ax: Axes | None = None,
    save_path: str | Path | None = None,
) -> Figure:
    """Plot adaptive theta trajectory with 95% CI band and random probe markers."""
    fig, target_ax = _prepare_axes(ax, figsize=(8.5, 5.0))

    if result.trace:
        steps = np.asarray([s.step + 1 for s in result.trace], dtype=np.int64)
        thetas = np.asarray([s.theta_after for s in result.trace], dtype=np.float64)
        ses = np.asarray([s.se_after for s in result.trace], dtype=np.float64)
        probes = np.asarray([s.is_random_probe for s in result.trace], dtype=np.bool_)

        ci_low = thetas - 1.96 * ses
        ci_high = thetas + 1.96 * ses

        target_ax.fill_between(
            steps,
            ci_low,
            ci_high,
            color=OKABE_ITO_PALETTE["sky_blue"],
            alpha=0.25,
            label="95% CI (theta +/- 1.96 SE)",
        )
        target_ax.plot(
            steps,
            thetas,
            color=OKABE_ITO_PALETTE["blue"],
            linewidth=2.0,
            zorder=2,
            label="Estimated theta",
        )
        if np.any(~probes):
            target_ax.scatter(
                steps[~probes],
                thetas[~probes],
                c=OKABE_ITO_PALETTE["blue"],
                marker="o",
                s=28,
                zorder=3,
                label="Adaptive item",
            )
        if np.any(probes):
            target_ax.scatter(
                steps[probes],
                thetas[probes],
                c=OKABE_ITO_PALETTE["orange"],
                marker="D",
                s=58,
                edgecolors="#111111",
                linewidths=0.7,
                zorder=4,
                label="Random safety probe",
            )

    if true_theta is not None:
        target_ax.axhline(
            true_theta,
            color=OKABE_ITO_PALETTE["bluish_green"],
            linestyle="--",
            linewidth=1.8,
            zorder=1,
            label=f"True theta ({true_theta:+.2f})",
        )

    return _finalize_plot(
        fig=fig,
        ax=target_ax,
        xlabel="Items Administered",
        ylabel="Estimated Capability (theta)",
        title=f"CAT Trajectory ({result.stopped_reason}, n={result.n_items_administered})",
        save_path=save_path,
    )
