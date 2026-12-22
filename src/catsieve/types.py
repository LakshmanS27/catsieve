"""Core data structures and protocols for CatSieve."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray


class SieveStatus(StrEnum):
    """Diagnostic status assigned to a benchmark item by the Sieve."""

    HEALTHY = "healthy"
    INVERTED_DISCRIMINATION = "inverted_discrimination"
    LOW_SIGNAL = "low_signal"
    CEILING_SATURATED = "ceiling_saturated"
    FLOOR_SATURATED = "floor_saturated"
    INSUFFICIENT_SUPPORT = "insufficient_support"
    DIF_FLAGGED = "dif_flagged"


@dataclass(frozen=True)
class EvalContextFingerprint:
    """Evaluation context metadata used to track invariance and detect DIF."""

    model_family: str = "unknown"
    quantization: str = "unknown"
    prompt_template_hash: str = "unknown"
    parser_version: str = "unknown"
    harness_version: str = "unknown"
    num_fewshot: int | None = None
    extra: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EvalContextFingerprint:
        return cls(
            model_family=str(data.get("model_family", "unknown")),
            quantization=str(data.get("quantization", "unknown")),
            prompt_template_hash=str(data.get("prompt_template_hash", "unknown")),
            parser_version=str(data.get("parser_version", "unknown")),
            harness_version=str(data.get("harness_version", "unknown")),
            num_fewshot=data.get("num_fewshot"),
            extra=dict(data.get("extra", {})),
        )


@dataclass(frozen=True)
class ItemMeta:
    """Metadata describing a single benchmark evaluation item."""

    item_id: str
    domain: str = "default"
    subtask: str = "default"
    prompt_hash: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CheckpointMeta:
    """Metadata describing an evaluated model checkpoint or prompt revision."""

    checkpoint_id: str
    fingerprint: EvalContextFingerprint = field(default_factory=EvalContextFingerprint)
    reported_score: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class EvalMatrix:
    """Maskable binary checkpoint-by-item evaluation matrix (M x N)."""

    responses: NDArray[np.uint8]
    mask: NDArray[np.bool_]
    checkpoints: list[CheckpointMeta]
    items: list[ItemMeta]

    def __post_init__(self) -> None:
        self.responses = np.asarray(self.responses, dtype=np.uint8)
        self.mask = np.asarray(self.mask, dtype=np.bool_)
        if self.responses.ndim != 2 or self.mask.ndim != 2:
            raise ValueError("responses and mask must be 2D arrays")
        if self.responses.shape != self.mask.shape:
            raise ValueError(
                f"Shape mismatch: responses={self.responses.shape}, mask={self.mask.shape}"
            )
        m, n = self.responses.shape
        if len(self.checkpoints) != m:
            raise ValueError(
                f"Expected {m} checkpoint metadata entries, got {len(self.checkpoints)}"
            )
        if len(self.items) != n:
            raise ValueError(f"Expected {n} item metadata entries, got {len(self.items)}")
        if m > 0 and n > 0:
            observed = self.responses[self.mask]
            if observed.size > 0 and not np.all((observed == 0) | (observed == 1)):
                raise ValueError("Observed responses must be binary (0 or 1)")
        ckpt_ids = [c.checkpoint_id for c in self.checkpoints]
        if len(set(ckpt_ids)) != len(ckpt_ids):
            raise ValueError("Duplicate checkpoint_id entries in EvalMatrix")
        item_ids = [it.item_id for it in self.items]
        if len(set(item_ids)) != len(item_ids):
            raise ValueError("Duplicate item_id entries in EvalMatrix")

    @property
    def n_checkpoints(self) -> int:
        return int(self.responses.shape[0])

    @property
    def n_items(self) -> int:
        return int(self.responses.shape[1])

    @property
    def observation_rate(self) -> float:
        if self.mask.size == 0:
            return 0.0
        return float(np.mean(self.mask))

    @property
    def domains(self) -> list[str]:
        return sorted({it.domain for it in self.items})

    def domain_indices(self) -> dict[str, NDArray[np.intp]]:
        mapping: dict[str, list[int]] = {}
        for idx, item in enumerate(self.items):
            mapping.setdefault(item.domain, []).append(idx)
        return {k: np.asarray(v, dtype=np.intp) for k, v in mapping.items()}

    def item_pass_rates(self) -> NDArray[np.float64]:
        counts = self.mask.sum(axis=0)
        passed = (self.responses * self.mask).sum(axis=0)
        rates = np.full(self.n_items, np.nan, dtype=np.float64)
        valid = counts > 0
        rates[valid] = passed[valid] / counts[valid]
        return rates

    def checkpoint_pass_rates(self) -> NDArray[np.float64]:
        counts = self.mask.sum(axis=1)
        passed = (self.responses * self.mask).sum(axis=1)
        rates = np.full(self.n_checkpoints, np.nan, dtype=np.float64)
        valid = counts > 0
        rates[valid] = passed[valid] / counts[valid]
        return rates

    def subset_checkpoints(self, indices: Sequence[int] | NDArray[np.intp]) -> EvalMatrix:
        idx = np.asarray(indices, dtype=np.intp)
        return EvalMatrix(
            responses=self.responses[idx, :].copy(),
            mask=self.mask[idx, :].copy(),
            checkpoints=[self.checkpoints[int(i)] for i in idx],
            items=list(self.items),
        )

    def subset_items(self, indices: Sequence[int] | NDArray[np.intp]) -> EvalMatrix:
        idx = np.asarray(indices, dtype=np.intp)
        return EvalMatrix(
            responses=self.responses[:, idx].copy(),
            mask=self.mask[:, idx].copy(),
            checkpoints=list(self.checkpoints),
            items=[self.items[int(i)] for i in idx],
        )


@dataclass(frozen=True)
class ItemCalibration:
    """Calibrated 2PL IRT parameters and operational metadata for one item."""

    item_id: str
    domain: str
    subtask: str
    discrimination: float
    intercept: float
    difficulty: float | None
    se_discrimination: float | None = None
    se_intercept: float | None = None
    pass_rate: float = 0.0
    n_observed: int = 0
    point_biserial: float | None = None
    peak_info: float = 0.0
    exposure_prob: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ItemCalibration:
        return cls(**data)


@dataclass(frozen=True)
class ItemDiagnostic:
    """Diagnostic classification and rationale produced by the Sieve for an item."""

    item_id: str
    status: SieveStatus
    flags: tuple[SieveStatus, ...]
    reason: str
    calibration: ItemCalibration
    dif_p_value: float | None = None
    dif_q_value: float | None = None
    dif_strata: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["status"] = self.status.value
        d["flags"] = [f.value for f in self.flags]
        return d


@dataclass
class SieveReport:
    """Summary and per-item diagnostics from running the 2PL IRT Sieve."""

    diagnostics: list[ItemDiagnostic]
    summary_counts: dict[str, int]
    em_converged: bool
    em_iterations: int
    log_posterior: float
    context_strata_audited: list[str] = field(default_factory=list)

    @property
    def healthy_item_ids(self) -> list[str]:
        return [d.item_id for d in self.diagnostics if d.status == SieveStatus.HEALTHY]

    @property
    def flagged_item_ids(self) -> list[str]:
        return [d.item_id for d in self.diagnostics if d.status != SieveStatus.HEALTHY]

    def to_dict(self) -> dict[str, Any]:
        return {
            "summary_counts": dict(self.summary_counts),
            "em_converged": self.em_converged,
            "em_iterations": self.em_iterations,
            "log_posterior": self.log_posterior,
            "context_strata_audited": list(self.context_strata_audited),
            "n_total": len(self.diagnostics),
            "n_healthy": len(self.healthy_item_ids),
            "n_flagged": len(self.flagged_item_ids),
            "diagnostics": [d.to_dict() for d in self.diagnostics],
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def to_markdown(self, max_flagged_rows: int = 25) -> str:
        lines = [
            "# CatSieve Item Diagnostic Report",
            "",
            f"- **Total items:** {len(self.diagnostics)}",
            f"- **Healthy items:** {len(self.healthy_item_ids)}",
            f"- **Flagged items:** {len(self.flagged_item_ids)}",
            f"- **EM converged:** {self.em_converged} ({self.em_iterations} iterations, "
            f"log-posterior={self.log_posterior:.2f})",
            "",
            "## Status Breakdown",
            "",
            "| Status | Count |",
            "|---|---:|",
        ]
        for status, count in sorted(self.summary_counts.items()):
            lines.append(f"| `{status}` | {count} |")

        flagged = [d for d in self.diagnostics if d.status != SieveStatus.HEALTHY]
        if flagged:
            lines.extend(
                [
                    "",
                    f"## Sample Flagged Items (showing up to {max_flagged_rows})",
                    "",
                    "| Item ID | Domain | Status | a (disc) | b (diff) | Pass Rate | Reason |",
                    "|---|---|---|---:|---:|---:|---|",
                ]
            )
            for d in flagged[:max_flagged_rows]:
                b_str = (
                    f"{d.calibration.difficulty:.2f}"
                    if d.calibration.difficulty is not None
                    else "N/A"
                )
                lines.append(
                    f"| `{d.item_id}` | `{d.calibration.domain}` | `{d.status.value}` | "
                    f"{d.calibration.discrimination:.3f} | {b_str} | "
                    f"{d.calibration.pass_rate:.3f} | {d.reason} |"
                )
        return "\n".join(lines)


@dataclass
class ItemBank:
    """Calibrated active item bank used by the CAT engine."""

    items: list[ItemCalibration]
    quarantined_ids: list[str] = field(default_factory=list)
    checkpoint_thetas: dict[str, float] = field(default_factory=dict)
    prior_mean: float = 0.0
    prior_std: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        item_ids = [it.item_id for it in self.items]
        if len(set(item_ids)) != len(item_ids):
            raise ValueError("Duplicate item_id in ItemBank")
        for it in self.items:
            if it.difficulty is None or not np.isfinite(it.difficulty):
                raise ValueError(f"Active item {it.item_id} must have finite difficulty")
            if it.discrimination <= 0.0 or not np.isfinite(it.discrimination):
                raise ValueError(f"Active item {it.item_id} must have positive discrimination")
            if not (0.0 < it.exposure_prob <= 1.0):
                raise ValueError(f"Active item {it.item_id} exposure_prob must be in (0, 1]")

    @property
    def n_items(self) -> int:
        return len(self.items)

    @property
    def item_ids(self) -> list[str]:
        return [it.item_id for it in self.items]

    @property
    def domains(self) -> list[str]:
        return sorted({it.domain for it in self.items})

    @property
    def a_array(self) -> NDArray[np.float64]:
        return np.asarray([it.discrimination for it in self.items], dtype=np.float64)

    @property
    def b_array(self) -> NDArray[np.float64]:
        return np.asarray(
            [it.difficulty for it in self.items if it.difficulty is not None], dtype=np.float64
        )

    @property
    def d_array(self) -> NDArray[np.float64]:
        return np.asarray([it.intercept for it in self.items], dtype=np.float64)

    @property
    def exposure_probs(self) -> NDArray[np.float64]:
        return np.asarray([it.exposure_prob for it in self.items], dtype=np.float64)

    def index_by_id(self) -> dict[str, int]:
        return {it.item_id: idx for idx, it in enumerate(self.items)}

    def to_dict(self) -> dict[str, Any]:
        return {
            "items": [it.to_dict() for it in self.items],
            "quarantined_ids": list(self.quarantined_ids),
            "checkpoint_thetas": dict(self.checkpoint_thetas),
            "prior_mean": self.prior_mean,
            "prior_std": self.prior_std,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ItemBank:
        return cls(
            items=[ItemCalibration.from_dict(it) for it in data["items"]],
            quarantined_ids=list(data.get("quarantined_ids", [])),
            checkpoint_thetas=dict(data.get("checkpoint_thetas", {})),
            prior_mean=float(data.get("prior_mean", 0.0)),
            prior_std=float(data.get("prior_std", 1.0)),
            metadata=dict(data.get("metadata", {})),
        )

    def save_json(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load_json(cls, path: str | Path) -> ItemBank:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)


class ItemEvaluator(Protocol):
    """Protocol for evaluating a model/prompt on one calibrated item."""

    def evaluate_item(self, item: ItemCalibration) -> bool:
        """Return True if the evaluated model passes `item`, else False."""


@dataclass(frozen=True)
class CATStep:
    """Single step trace in an adaptive CAT session."""

    step: int
    item_id: str
    domain: str
    response: int
    theta_before: float
    theta_after: float
    se_after: float
    fisher_info: float
    is_random_probe: bool = False


@dataclass(frozen=True)
class DomainEstimate:
    """Per-domain capability and projected accuracy estimate from a CAT run."""

    domain: str
    n_items: int
    theta: float
    se: float
    projected_accuracy: float
    projected_ci_low: float
    projected_ci_high: float


@dataclass
class CATResult:
    """Final adaptive testing result with capability, uncertainty, and trace."""

    theta: float
    se: float
    projected_accuracy: float
    projected_ci_low: float
    projected_ci_high: float
    n_items_administered: int
    n_bank_items: int
    stopped_reason: str
    domain_estimates: dict[str, DomainEstimate]
    trace: list[CATStep]

    def to_dict(self) -> dict[str, Any]:
        return {
            "theta": self.theta,
            "se": self.se,
            "projected_accuracy": self.projected_accuracy,
            "projected_ci_low": self.projected_ci_low,
            "projected_ci_high": self.projected_ci_high,
            "n_items_administered": self.n_items_administered,
            "n_bank_items": self.n_bank_items,
            "stopped_reason": self.stopped_reason,
            "domain_estimates": {k: asdict(v) for k, v in self.domain_estimates.items()},
            "trace": [asdict(s) for s in self.trace],
        }

    def summary(self) -> str:
        margin = 0.5 * (self.projected_ci_high - self.projected_ci_low)
        return (
            f"theta={self.theta:+.3f} (SE={self.se:.3f}) | "
            f"projected_score={100.0 * self.projected_accuracy:.2f}% "
            f"+/- {100.0 * margin:.2f}% (95% CI) | "
            f"items={self.n_items_administered}/{self.n_bank_items} "
            f"[{self.stopped_reason}]"
        )
