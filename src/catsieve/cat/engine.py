"""Computerized Adaptive Testing (CAT) execution engine and evaluators."""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from catsieve.cat.estimator import EAPThetaEstimator, LaplaceThetaEstimator, ThetaEstimator
from catsieve.cat.selector import ItemSelector, SelectorConfig
from catsieve.cat.stopping import StoppingConfig, StoppingCriterion
from catsieve.irt.model import projected_bank_accuracy
from catsieve.types import (
    CATResult,
    CATStep,
    DomainEstimate,
    EvalMatrix,
    ItemBank,
    ItemCalibration,
    ItemEvaluator,
)


class CallableEvaluator:
    """Adapter wrapping a Python callable as an :class:`ItemEvaluator`."""

    def __init__(self, fn: Callable[[ItemCalibration], bool]) -> None:
        self.fn = fn

    def evaluate_item(self, item: ItemCalibration) -> bool:
        """Evaluate ``item`` by delegating to the wrapped callable."""
        return bool(self.fn(item))


class MatrixReplayEvaluator:
    """Offline evaluator replaying recorded binary responses from an :class:`EvalMatrix`."""

    def __init__(
        self,
        matrix: EvalMatrix,
        checkpoint_idx: int,
        skip_missing: bool = True,
    ) -> None:
        if checkpoint_idx < -matrix.n_checkpoints or checkpoint_idx >= matrix.n_checkpoints:
            raise IndexError(
                f"checkpoint_idx={checkpoint_idx} out of range for "
                f"{matrix.n_checkpoints} checkpoints"
            )
        self.matrix = matrix
        self.checkpoint_idx = (
            checkpoint_idx if checkpoint_idx >= 0 else matrix.n_checkpoints + checkpoint_idx
        )
        self.skip_missing = skip_missing
        self._item_index: dict[str, int] = {
            it.item_id: idx for idx, it in enumerate(matrix.items)
        }
        row_mask = matrix.mask[self.checkpoint_idx]
        self._available_item_ids: set[str] = {
            matrix.items[idx].item_id for idx in range(matrix.n_items) if bool(row_mask[idx])
        }

    @property
    def checkpoint_id(self) -> str:
        return self.matrix.checkpoints[self.checkpoint_idx].checkpoint_id

    @property
    def available_item_ids(self) -> set[str]:
        """Item IDs observed (unmasked) for this checkpoint."""
        return set(self._available_item_ids)

    def evaluate_item(self, item: ItemCalibration) -> bool:
        """Return the recorded binary pass/fail outcome for ``item``."""
        col = self._item_index.get(item.item_id)
        if col is None or not bool(self.matrix.mask[self.checkpoint_idx, col]):
            raise KeyError(
                f"Item {item.item_id!r} is missing at checkpoint_idx={self.checkpoint_idx}"
            )
        return bool(self.matrix.responses[self.checkpoint_idx, col] == 1)


class CATEngine:
    """Adaptive testing engine coordinating estimation, selection, and stopping."""

    def __init__(
        self,
        bank: ItemBank,
        selector_config: SelectorConfig | None = None,
        stopping_config: StoppingConfig | None = None,
        estimator_mode: Literal["laplace", "eap"] = "laplace",
        estimator: ThetaEstimator | None = None,
    ) -> None:
        self.bank = bank
        self.selector_config = selector_config if selector_config is not None else SelectorConfig()
        self.stopping_config = stopping_config if stopping_config is not None else StoppingConfig()
        self.estimator_mode = estimator_mode
        self.selector = ItemSelector(bank=bank, config=self.selector_config)
        self.stopping = StoppingCriterion(config=self.stopping_config)

        if estimator is not None:
            self.estimator: ThetaEstimator = estimator
        elif estimator_mode == "laplace":
            self.estimator = LaplaceThetaEstimator(
                prior_mean=bank.prior_mean,
                prior_std=bank.prior_std,
            )
        elif estimator_mode == "eap":
            self.estimator = EAPThetaEstimator(
                prior_mean=bank.prior_mean,
                prior_std=bank.prior_std,
            )
        else:
            raise ValueError(
                f"Unsupported estimator_mode {estimator_mode!r}; expected 'laplace' or 'eap'"
            )

        self._bank_a: NDArray[np.float64] = bank.a_array
        self._bank_b: NDArray[np.float64] = bank.b_array
        self._domain_ab: dict[str, tuple[NDArray[np.float64], NDArray[np.float64]]] = {}
        for domain in bank.domains:
            dom_items = [it for it in bank.items if it.domain == domain]
            self._domain_ab[domain] = (
                np.asarray([it.discrimination for it in dom_items], dtype=np.float64),
                np.asarray(
                    [it.difficulty for it in dom_items if it.difficulty is not None],
                    dtype=np.float64,
                ),
            )

    def _resolve_eligible_ids(
        self,
        evaluator: ItemEvaluator,
        eligible_item_ids: set[str] | None,
    ) -> set[str]:
        eligible = set(self.bank.item_ids)
        if eligible_item_ids is not None:
            eligible &= eligible_item_ids
        if getattr(evaluator, "skip_missing", False):
            available = getattr(evaluator, "available_item_ids", None)
            if available is not None:
                eligible &= set(available)
        return eligible

    def run(
        self,
        evaluator: ItemEvaluator,
        eligible_item_ids: set[str] | None = None,
    ) -> CATResult:
        """Execute an adaptive test session against ``evaluator``."""
        eligible = self._resolve_eligible_ids(evaluator, eligible_item_ids)

        theta = float(self.bank.prior_mean)
        se = float(self.bank.prior_std)
        administered_ids: set[str] = set()
        a_admin: list[float] = []
        b_admin: list[float] = []
        y_admin: list[int] = []

        domains = self.bank.domains
        domain_a: dict[str, list[float]] = {d: [] for d in domains}
        domain_b: dict[str, list[float]] = {d: [] for d in domains}
        domain_y: dict[str, list[int]] = {d: [] for d in domains}
        domain_thetas: dict[str, float] = {d: float(self.bank.prior_mean) for d in domains}
        domain_ses: dict[str, float] = {d: float(self.bank.prior_std) for d in domains}
        domain_counts: dict[str, int] = {d: 0 for d in domains}

        trace: list[CATStep] = []
        stratified = self.stopping_config.domain_se_threshold is not None
        stopped_reason = "bank_exhausted"

        step = 0
        remaining = len(eligible)
        while remaining > 0:
            item, fisher_info, is_probe = self.selector.select_next(
                theta=theta,
                administered_ids=administered_ids,
                domain_counts=domain_counts,
                domain_ses=domain_ses,
                stratified_stopping=stratified,
                eligible_ids=eligible,
                step=step,
            )
            passed = bool(evaluator.evaluate_item(item))
            response = 1 if passed else 0
            theta_before = theta

            assert item.difficulty is not None
            administered_ids.add(item.item_id)
            remaining -= 1
            a_admin.append(item.discrimination)
            b_admin.append(item.difficulty)
            y_admin.append(response)
            theta, se = self.estimator.estimate(a_admin, b_admin, y_admin)

            d = item.domain
            domain_a[d].append(item.discrimination)
            domain_b[d].append(item.difficulty)
            domain_y[d].append(response)
            domain_counts[d] += 1
            d_theta, d_se = self.estimator.estimate(domain_a[d], domain_b[d], domain_y[d])
            domain_thetas[d] = d_theta
            domain_ses[d] = d_se

            trace.append(
                CATStep(
                    step=step,
                    item_id=item.item_id,
                    domain=d,
                    response=response,
                    theta_before=theta_before,
                    theta_after=theta,
                    se_after=se,
                    fisher_info=fisher_info,
                    is_random_probe=is_probe,
                )
            )
            step += 1

            reason = self.stopping.should_stop(
                n_administered=step,
                se=se,
                domain_ses=domain_ses,
                remaining_items=remaining,
            )
            if reason is not None:
                stopped_reason = reason
                break

        proj_acc, ci_low, ci_high = projected_bank_accuracy(
            theta, self._bank_a, self._bank_b, se=se
        )
        domain_estimates: dict[str, DomainEstimate] = {}
        for d in domains:
            dom_a, dom_b = self._domain_ab[d]
            d_acc, d_low, d_high = projected_bank_accuracy(
                domain_thetas[d], dom_a, dom_b, se=domain_ses[d]
            )
            domain_estimates[d] = DomainEstimate(
                domain=d,
                n_items=domain_counts[d],
                theta=domain_thetas[d],
                se=domain_ses[d],
                projected_accuracy=d_acc,
                projected_ci_low=d_low,
                projected_ci_high=d_high,
            )

        return CATResult(
            theta=theta,
            se=se,
            projected_accuracy=proj_acc,
            projected_ci_low=ci_low,
            projected_ci_high=ci_high,
            n_items_administered=len(trace),
            n_bank_items=self.bank.n_items,
            stopped_reason=stopped_reason,
            domain_estimates=domain_estimates,
            trace=trace,
        )

    def evaluate_matrix(self, matrix: EvalMatrix) -> list[CATResult]:
        """Run offline CAT replay across every checkpoint in ``matrix``."""
        return [
            self.run(MatrixReplayEvaluator(matrix=matrix, checkpoint_idx=idx, skip_missing=True))
            for idx in range(matrix.n_checkpoints)
        ]
