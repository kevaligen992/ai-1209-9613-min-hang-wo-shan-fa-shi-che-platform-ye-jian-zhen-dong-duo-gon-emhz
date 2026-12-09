from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any


class ShardReductionError(ValueError):
    """Base error for cross-station shard reduction."""


class ShardDigestConflictError(ShardReductionError):
    """Raised when merging shards generated under different calibration digests."""


@dataclass(frozen=True)
class ShardAccumulator:
    shard_id: str
    calibration_rev: str
    config_digest: str
    active_count: int
    masked_count: int
    sum_bias: Decimal
    sum_clearance_z: Decimal
    sum_amp_z: Decimal
    sum_harmonic_z: Decimal
    sum_label: Decimal
    sum_rpm: Decimal
    grad_bias: Decimal
    grad_clearance: Decimal
    grad_amp: Decimal
    grad_harmonic: Decimal
    station_counts: dict[str, int] = field(default_factory=dict)
    canonical_digest: str = ""

    def feature_means(self) -> tuple[float, float, float, float]:
        if self.active_count <= 0:
            return (0.0, 0.0, 0.0, 0.0)
        n = Decimal(self.active_count)
        return (
            float(self.sum_bias / n),
            float(self.sum_clearance_z / n),
            float(self.sum_amp_z / n),
            float(self.sum_harmonic_z / n),
        )

    def gradient_sum_tuple(self) -> tuple[float, float, float, float]:
        return (
            float(self.grad_bias),
            float(self.grad_clearance),
            float(self.grad_amp),
            float(self.grad_harmonic),
        )

    def mean_gradient_tuple(self) -> tuple[float, float, float, float]:
        if self.active_count <= 0:
            return (0.0, 0.0, 0.0, 0.0)
        n = Decimal(self.active_count)
        return (
            float(self.grad_bias / n),
            float(self.grad_clearance / n),
            float(self.grad_amp / n),
            float(self.grad_harmonic / n),
        )

    def mean_rpm(self) -> float:
        if self.active_count <= 0:
            return 0.0
        return float(self.sum_rpm / Decimal(self.active_count))

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "shard_id": self.shard_id,
            "calibration_rev": self.calibration_rev,
            "config_digest": self.config_digest,
            "active_count": self.active_count,
            "masked_count": self.masked_count,
            "feature_means": list(self.feature_means()),
            "mean_gradient": list(self.mean_gradient_tuple()),
            "mean_rpm": self.mean_rpm(),
            "station_counts": dict(sorted(self.station_counts.items())),
            "canonical_digest": self.canonical_digest,
        }


def build_payload_digest(payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]
