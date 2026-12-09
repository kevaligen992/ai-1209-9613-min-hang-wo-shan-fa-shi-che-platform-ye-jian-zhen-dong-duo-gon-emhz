from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Any


class GradientAccumError(RuntimeError):
    """Base error for rotor flutter gradient accumulation."""


class StaleAccumulatorError(GradientAccumError):
    """Raised when an accumulator or shard belongs to a superseded calibration digest."""


@dataclass(frozen=True)
class RotorGradientBucket:
    bucket_id: str
    calibration_rev: str
    config_digest: str
    active_count: int
    masked_count: int
    grad_sum_bias: Decimal
    grad_sum_clearance: Decimal
    grad_sum_amp: Decimal
    grad_sum_harmonic: Decimal
    rpm_sum: Decimal
    micro_batches_folded: int

    def mean_gradient(self) -> tuple[float, float, float, float]:
        if self.active_count <= 0:
            return (0.0, 0.0, 0.0, 0.0)
        n = Decimal(self.active_count)
        return (
            float(self.grad_sum_bias / n),
            float(self.grad_sum_clearance / n),
            float(self.grad_sum_amp / n),
            float(self.grad_sum_harmonic / n),
        )

    def mean_rpm(self) -> float:
        if self.active_count <= 0:
            return 0.0
        return float(self.rpm_sum / Decimal(self.active_count))


@dataclass(frozen=True)
class OptimizerStepResult:
    calibration_rev: str
    config_digest: str
    active_count: int
    masked_count: int
    raw_grad_norm: float
    clipped_grad_norm: float
    was_clipped: bool
    effective_lr: float
    mean_rpm: float
    weight_delta: tuple[float, float, float, float]
    updated_weights: tuple[float, float, float, float]
    skipped_empty: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "calibration_rev": self.calibration_rev,
            "config_digest": self.config_digest,
            "active_count": self.active_count,
            "masked_count": self.masked_count,
            "raw_grad_norm": self.raw_grad_norm,
            "clipped_grad_norm": self.clipped_grad_norm,
            "was_clipped": self.was_clipped,
            "effective_lr": self.effective_lr,
            "mean_rpm": self.mean_rpm,
            "weight_delta": list(self.weight_delta),
            "updated_weights": list(self.updated_weights),
            "skipped_empty": self.skipped_empty,
        }
