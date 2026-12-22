"""Stopping criteria for Computerized Adaptive Testing sessions."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class StoppingConfig:
    """Configuration for CAT stopping thresholds and item-count bounds."""

    se_threshold: float = 0.18
    domain_se_threshold: float | None = None
    min_items: int = 10
    max_items: int = 150

    def __post_init__(self) -> None:
        if not np.isfinite(self.se_threshold) or self.se_threshold <= 0.0:
            raise ValueError(f"se_threshold must be positive and finite, got {self.se_threshold}")
        if self.domain_se_threshold is not None and (
            not np.isfinite(self.domain_se_threshold) or self.domain_se_threshold <= 0.0
        ):
            raise ValueError(
                f"domain_se_threshold must be positive and finite, got {self.domain_se_threshold}"
            )
        if self.min_items < 0:
            raise ValueError(f"min_items must be >= 0, got {self.min_items}")
        if self.max_items < 1:
            raise ValueError(f"max_items must be >= 1, got {self.max_items}")
        if self.min_items > self.max_items:
            raise ValueError(
                f"min_items ({self.min_items}) cannot exceed max_items ({self.max_items})"
            )


class StoppingCriterion:
    """Evaluates whether an adaptive test session should terminate."""

    def __init__(self, config: StoppingConfig | None = None) -> None:
        self.config = config if config is not None else StoppingConfig()

    def should_stop(
        self,
        n_administered: int,
        se: float,
        domain_ses: Mapping[str, float],
        remaining_items: int,
    ) -> str | None:
        """Return the stopping reason string if a stopping rule triggers, else None."""
        if n_administered >= self.config.min_items:
            if self.config.domain_se_threshold is not None and domain_ses:
                if se <= self.config.se_threshold and all(
                    d_se <= self.config.domain_se_threshold for d_se in domain_ses.values()
                ):
                    return "stratified_se_threshold_reached"
            elif se <= self.config.se_threshold:
                return "se_threshold_reached"

        if n_administered >= self.config.max_items:
            return "max_items_reached"
        if remaining_items <= 0:
            return "bank_exhausted"
        return None
