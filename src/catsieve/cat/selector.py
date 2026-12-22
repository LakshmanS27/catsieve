"""Adaptive item selection, domain balancing, random probing, and Sympson-Hetter control."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from catsieve.cat.estimator import LaplaceThetaEstimator
from catsieve.irt.model import fisher_info_2pl, prob_2pl
from catsieve.types import ItemBank, ItemCalibration


@dataclass(frozen=True)
class SelectorConfig:
    """Configuration for adaptive item selection and exposure control."""

    domain_weights: dict[str, float] | None = None
    random_probe_rate: float = 0.08
    top_k_randomesque: int = 3
    use_exposure_control: bool = True
    seed: int | None = 42

    def __post_init__(self) -> None:
        if not (0.0 <= self.random_probe_rate <= 1.0):
            raise ValueError(
                f"random_probe_rate must be in [0, 1], got {self.random_probe_rate}"
            )
        if self.top_k_randomesque < 1:
            raise ValueError(
                f"top_k_randomesque must be >= 1, got {self.top_k_randomesque}"
            )
        if self.domain_weights is not None:
            if not self.domain_weights:
                raise ValueError("domain_weights cannot be an empty dictionary")
            for domain, weight in self.domain_weights.items():
                if not np.isfinite(weight) or weight < 0.0:
                    raise ValueError(
                        f"Invalid weight {weight} for domain {domain!r}; must be >= 0"
                    )
            if sum(self.domain_weights.values()) <= 0.0:
                raise ValueError("domain_weights must have a positive sum")


class ItemSelector:
    """Selects the next benchmark item with domain balancing and exposure control."""

    def __init__(self, bank: ItemBank, config: SelectorConfig | None = None) -> None:
        self.bank = bank
        self.config = config if config is not None else SelectorConfig()
        self._rng = np.random.default_rng(self.config.seed)
        self._a: NDArray[np.float64] = bank.a_array
        self._b: NDArray[np.float64] = bank.b_array
        self._exposure: NDArray[np.float64] = bank.exposure_probs
        self._domains: list[str] = bank.domains
        self._domain_indices: dict[str, NDArray[np.intp]] = {}
        raw_dom: dict[str, list[int]] = {}
        for idx, item in enumerate(bank.items):
            raw_dom.setdefault(item.domain, []).append(idx)
        for dom, idxs in raw_dom.items():
            self._domain_indices[dom] = np.asarray(idxs, dtype=np.intp)
        self._domain_item_pairs: dict[str, list[tuple[int, str]]] = {
            dom: [(int(i), bank.items[int(i)].item_id) for i in idxs]
            for dom, idxs in self._domain_indices.items()
        }
        self._weights = self._resolve_domain_weights()

    def _resolve_domain_weights(self) -> dict[str, float]:
        if not self._domains:
            return {}
        if self.config.domain_weights is None:
            uniform = 1.0 / len(self._domains)
            return {d: uniform for d in self._domains}
        raw = {d: float(self.config.domain_weights.get(d, 0.0)) for d in self._domains}
        total = sum(raw.values())
        if total <= 0.0:
            raise ValueError("domain_weights assigns zero total weight to bank domains")
        return {d: w / total for d, w in raw.items()}

    def _available_by_domain(
        self,
        administered_ids: set[str],
        eligible_ids: set[str] | None,
    ) -> dict[str, NDArray[np.intp]]:
        available: dict[str, NDArray[np.intp]] = {}
        if eligible_ids is None:
            for domain, pairs in self._domain_item_pairs.items():
                rem = [idx for idx, iid in pairs if iid not in administered_ids]
                if rem:
                    available[domain] = np.asarray(rem, dtype=np.intp)
        else:
            for domain, pairs in self._domain_item_pairs.items():
                rem = [
                    idx
                    for idx, iid in pairs
                    if iid not in administered_ids and iid in eligible_ids
                ]
                if rem:
                    available[domain] = np.asarray(rem, dtype=np.intp)
        return available

    def _available_by_domain_mask(
        self,
        avail_mask: NDArray[np.bool_],
    ) -> dict[str, NDArray[np.intp]]:
        available: dict[str, NDArray[np.intp]] = {}
        for domain, idxs in self._domain_indices.items():
            rem = idxs[avail_mask[idxs]]
            if rem.size > 0:
                available[domain] = rem
        return available

    def _pick_target_domain(
        self,
        avail_domains: list[str],
        domain_counts: Mapping[str, int],
        domain_ses: Mapping[str, float] | None,
        stratified_stopping: bool,
        rng: np.random.Generator,
    ) -> str:
        n_next = sum(domain_counts.values()) + 1
        deficits = {
            d: self._weights.get(d, 0.0) * n_next - float(domain_counts.get(d, 0))
            for d in avail_domains
        }
        if stratified_stopping and domain_ses is not None:
            se_vals = {d: float(domain_ses.get(d, float("inf"))) for d in avail_domains}
            max_se = max(se_vals.values())
            candidates = [d for d, val in se_vals.items() if val >= max_se - 1e-12]
        else:
            max_def = max(deficits.values())
            candidates = [d for d, val in deficits.items() if val >= max_def - 1e-12]

        if len(candidates) == 1:
            return candidates[0]
        if stratified_stopping and domain_ses is not None:
            max_def = max(deficits[d] for d in candidates)
            candidates = [d for d in candidates if deficits[d] >= max_def - 1e-12]
            if len(candidates) == 1:
                return candidates[0]
        return candidates[int(rng.integers(len(candidates)))]

    def _select_from_available(
        self,
        theta: float,
        avail_by_dom: Mapping[str, NDArray[np.intp]],
        domain_counts: Mapping[str, int],
        domain_ses: Mapping[str, float] | None,
        stratified_stopping: bool,
        step: int,
        active_rng: np.random.Generator,
    ) -> tuple[int, float, bool]:
        if not avail_by_dom:
            raise ValueError("No eligible unadministered items remaining in ItemBank")

        if (
            step > 0
            and self.config.random_probe_rate > 0.0
            and active_rng.random() < self.config.random_probe_rate
        ):
            all_avail = np.concatenate(list(avail_by_dom.values()))
            chosen_idx = int(all_avail[int(active_rng.integers(all_avail.size))])
            info = float(fisher_info_2pl(theta, self._a[chosen_idx], self._b[chosen_idx]))
            return chosen_idx, info, True

        target_domain = self._pick_target_domain(
            avail_domains=list(avail_by_dom.keys()),
            domain_counts=domain_counts,
            domain_ses=domain_ses,
            stratified_stopping=stratified_stopping,
            rng=active_rng,
        )
        dom_idxs = avail_by_dom[target_domain]
        infos = np.asarray(
            fisher_info_2pl(theta, self._a[dom_idxs], self._b[dom_idxs]), dtype=np.float64
        )
        order = np.argsort(-infos, kind="mergesort")
        ranked_idxs = dom_idxs[order]
        ranked_infos = infos[order]

        k = self.config.top_k_randomesque
        if self.config.use_exposure_control:
            admitted_positions: list[int] = []
            for pos, idx in enumerate(ranked_idxs):
                if active_rng.random() <= float(self._exposure[int(idx)]):
                    admitted_positions.append(pos)
                    if len(admitted_positions) >= k:
                        break
            if not admitted_positions:
                chosen_pos = 0
            else:
                chosen_pos = admitted_positions[int(active_rng.integers(len(admitted_positions)))]
        else:
            chosen_pos = int(active_rng.integers(min(k, len(ranked_idxs))))

        chosen_idx = int(ranked_idxs[chosen_pos])
        return chosen_idx, float(ranked_infos[chosen_pos]), False

    def select_next(
        self,
        theta: float,
        administered_ids: set[str],
        domain_counts: Mapping[str, int],
        domain_ses: Mapping[str, float] | None = None,
        stratified_stopping: bool = False,
        eligible_ids: set[str] | None = None,
        step: int = 0,
        rng: np.random.Generator | None = None,
    ) -> tuple[ItemCalibration, float, bool]:
        """Select the next item, returning ``(item, fisher_info, is_random_probe)``."""
        active_rng = rng if rng is not None else self._rng
        avail_by_dom = self._available_by_domain(administered_ids, eligible_ids)
        chosen_idx, info, is_probe = self._select_from_available(
            theta=theta,
            avail_by_dom=avail_by_dom,
            domain_counts=domain_counts,
            domain_ses=domain_ses,
            stratified_stopping=stratified_stopping,
            step=step,
            active_rng=active_rng,
        )
        return self.bank.items[chosen_idx], info, is_probe


def calibrate_sympson_hetter(
    bank: ItemBank,
    max_exposure_rate: float = 0.25,
    n_examinees: int = 300,
    max_items: int = 50,
    n_iters: int = 6,
    seed: int = 42,
) -> ItemBank:
    """Calibrate Sympson-Hetter item admission probabilities via simulated CAT runs."""
    if not (0.0 < max_exposure_rate <= 1.0):
        raise ValueError(f"max_exposure_rate must be in (0, 1], got {max_exposure_rate}")
    if n_examinees < 1 or max_items < 1 or n_iters < 1:
        raise ValueError("n_examinees, max_items, and n_iters must all be >= 1")
    if bank.n_items == 0:
        return ItemBank(
            items=[],
            quarantined_ids=list(bank.quarantined_ids),
            checkpoint_thetas=dict(bank.checkpoint_thetas),
            prior_mean=bank.prior_mean,
            prior_std=bank.prior_std,
            metadata=dict(bank.metadata),
        )

    rng = np.random.default_rng(seed)
    k_probs = np.ones(bank.n_items, dtype=np.float64)
    a_bank = bank.a_array
    b_bank = bank.b_array
    item_domains = [it.domain for it in bank.items]
    estimator = LaplaceThetaEstimator(prior_mean=bank.prior_mean, prior_std=bank.prior_std)
    n_steps = min(max_items, bank.n_items)
    a_buf = np.empty(n_steps, dtype=np.float64)
    b_buf = np.empty(n_steps, dtype=np.float64)
    y_buf = np.empty(n_steps, dtype=np.float64)
    avail_mask = np.ones(bank.n_items, dtype=np.bool_)

    for iter_idx in range(n_iters):
        working_items = [
            replace(item, exposure_prob=float(k_probs[i])) for i, item in enumerate(bank.items)
        ]
        working_bank = ItemBank(
            items=working_items,
            quarantined_ids=list(bank.quarantined_ids),
            checkpoint_thetas=dict(bank.checkpoint_thetas),
            prior_mean=bank.prior_mean,
            prior_std=bank.prior_std,
            metadata=dict(bank.metadata),
        )
        selector = ItemSelector(
            working_bank,
            SelectorConfig(
                use_exposure_control=True,
                seed=seed + iter_idx + 1,
            ),
        )
        admin_counts = np.zeros(bank.n_items, dtype=np.int64)
        thetas = rng.normal(loc=bank.prior_mean, scale=bank.prior_std, size=n_examinees)

        for theta_true in thetas:
            theta_hat = bank.prior_mean
            avail_mask.fill(True)
            domain_counts: dict[str, int] = {d: 0 for d in working_bank.domains}

            for step in range(n_steps):
                avail_by_dom = selector._available_by_domain_mask(avail_mask)
                idx, _, _ = selector._select_from_available(
                    theta=theta_hat,
                    avail_by_dom=avail_by_dom,
                    domain_counts=domain_counts,
                    domain_ses=None,
                    stratified_stopping=False,
                    step=step,
                    active_rng=rng,
                )
                admin_counts[idx] += 1
                avail_mask[idx] = False
                dom = item_domains[idx]
                domain_counts[dom] = domain_counts.get(dom, 0) + 1

                a_j = float(a_bank[idx])
                b_j = float(b_bank[idx])
                p = float(prob_2pl(float(theta_true), a_j, b_j))
                a_buf[step] = a_j
                b_buf[step] = b_j
                y_buf[step] = 1.0 if rng.random() < p else 0.0
                theta_hat, _ = estimator.estimate(
                    a_buf[: step + 1],
                    b_buf[: step + 1],
                    y_buf[: step + 1],
                    init_theta=theta_hat,
                )

        rates = admin_counts.astype(np.float64) / float(n_examinees)
        over = rates > max_exposure_rate
        k_probs[over] *= max_exposure_rate / rates[over]
        k_probs = np.clip(k_probs, 1e-4, 1.0)

    calibrated_items = [
        replace(item, exposure_prob=float(k_probs[i])) for i, item in enumerate(bank.items)
    ]
    meta = dict(bank.metadata)
    meta["sympson_hetter_max_exposure_rate"] = max_exposure_rate
    return ItemBank(
        items=calibrated_items,
        quarantined_ids=list(bank.quarantined_ids),
        checkpoint_thetas=dict(bank.checkpoint_thetas),
        prior_mean=bank.prior_mean,
        prior_std=bank.prior_std,
        metadata=meta,
    )
