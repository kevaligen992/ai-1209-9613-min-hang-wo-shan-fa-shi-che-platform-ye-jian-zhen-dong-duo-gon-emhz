from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from decimal import Decimal
from typing import Any, Sequence


class HangarStoreError(RuntimeError):
    """Base error for test-cell WAL ledger operations."""


class OptimisticLockError(HangarStoreError):
    """Raised when expected_lock_rev does not match current ledger revision."""


class IdempotencyConflictError(HangarStoreError):
    """Raised when an idempotency key is reused with mismatched payload digest."""


class CalibrationNotFoundError(HangarStoreError):
    """Raised when a requested calibration version does not exist."""


class RoundSessionError(HangarStoreError):
    """Base error for same-round continuation (同轮续算) session operations."""


class RoundNotFoundError(RoundSessionError):
    """Raised when a requested round session does not exist."""


class RoundStateError(RoundSessionError):
    """Raised when a round session is not in the required lifecycle state."""


class RoundConcurrencyConflictError(RoundSessionError):
    """Raised when a concurrent chunk commit altered the round sample registry; retryable."""


class RoundPublishError(RoundSessionError):
    """Raised when the system adjudicates a round as not publishable."""

    def __init__(self, message: str, reasons: Sequence[str] = ()) -> None:
        super().__init__(message)
        self.reasons = tuple(reasons)


@dataclass(frozen=True)
class CalibrationVersion:
    version_id: str
    nominal_clearance_um: float = 1450.0
    clearance_scale_um: float = 120.0
    nominal_amp_um: float = 42.0
    amp_scale_um: float = 18.0
    nominal_harmonic_db: float = 68.0
    harmonic_scale_db: float = 12.0
    base_lr: float = 0.05
    rpm_decay_rate: float = 0.00015
    grad_clip_norm: float = 1.5
    burst_z_threshold: float = 3.5
    burst_damping_factor: float = 0.25
    variance_floor: float = 1e-12

    def canonical_dict(self) -> dict[str, Any]:
        return {
            "version_id": self.version_id,
            "nominal_clearance_um": round(float(self.nominal_clearance_um), 10),
            "clearance_scale_um": round(float(self.clearance_scale_um), 10),
            "nominal_amp_um": round(float(self.nominal_amp_um), 10),
            "amp_scale_um": round(float(self.amp_scale_um), 10),
            "nominal_harmonic_db": round(float(self.nominal_harmonic_db), 10),
            "harmonic_scale_db": round(float(self.harmonic_scale_db), 10),
            "base_lr": round(float(self.base_lr), 10),
            "rpm_decay_rate": round(float(self.rpm_decay_rate), 10),
            "grad_clip_norm": round(float(self.grad_clip_norm), 10),
            "burst_z_threshold": round(float(self.burst_z_threshold), 10),
            "burst_damping_factor": round(float(self.burst_damping_factor), 10),
            "variance_floor": float(self.variance_floor),
        }

    @property
    def config_digest(self) -> str:
        raw = json.dumps(self.canonical_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]

    def to_json(self) -> str:
        return json.dumps(self.canonical_dict(), sort_keys=True)

    @classmethod
    def from_json(cls, payload: str) -> "CalibrationVersion":
        data = json.loads(payload)
        return cls(**data)


@dataclass(frozen=True)
class LedgerSnapshot:
    active_version: str
    active_digest: str
    lock_rev: int
    weights: tuple[float, float, float, float]
    total_samples: int
    retracted_frame_count: int
    quarantined_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "active_version": self.active_version,
            "active_digest": self.active_digest,
            "lock_rev": self.lock_rev,
            "weights": list(self.weights),
            "total_samples": self.total_samples,
            "retracted_frame_count": self.retracted_frame_count,
            "quarantined_count": self.quarantined_count,
        }


@dataclass(frozen=True)
class BatchCommitRecord:
    idempotency_key: str
    version_id: str
    config_digest: str
    frame_seqs: tuple[int, ...]
    sample_count: int
    weight_delta: tuple[float, float, float, float]
    payload_digest: str


@dataclass(frozen=True)
class CommitOutcome:
    idempotency_key: str
    deduplicated: bool
    lock_rev: int
    active_version: str
    weights: tuple[float, float, float, float]
    total_samples: int


@dataclass(frozen=True)
class RetractionOutcome:
    frame_seq: int
    retracted_commits: int
    lock_rev: int
    active_version: str
    weights: tuple[float, float, float, float]
    total_samples: int


@dataclass(frozen=True)
class RollbackOutcome:
    previous_version: str
    active_version: str
    active_digest: str
    lock_rev: int
    isolated_commits: int
    weights: tuple[float, float, float, float]
    total_samples: int


@dataclass(frozen=True)
class QuarantineRecord:
    frame_seq: int
    version_id: str
    reason: str
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RoundSampleRecord:
    """One received sample inside a round; the (round_id, sample_id) pair is the dedup key."""

    sample_id: str
    sample_digest: str
    frame_seq: int
    station_id: str
    active: bool


@dataclass(frozen=True)
class RoundAccumDelta:
    """Exact Decimal sufficient-statistic delta contributed by one committed chunk."""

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


@dataclass(frozen=True)
class RoundSessionState:
    """Full persisted state of a same-round continuation session."""

    round_id: str
    version_id: str
    config_digest: str
    base_weights: tuple[float, float, float, float]
    open_lock_rev: int
    expected_stations: tuple[str, ...]
    status: str
    active_count: int
    masked_count: int
    chunks_committed: int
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
    station_counts: dict[str, int]
    created_ms: int
    updated_ms: int
    published_weights: tuple[float, float, float, float] | None
    publish_delta: tuple[float, float, float, float] | None
    publish_lock_rev: int | None
    published_ms: int | None


@dataclass(frozen=True)
class RoundChunkOutcome:
    round_id: str
    chunk_key: str
    deduplicated: bool
    accepted_count: int
    duplicate_count: int
    active_count: int
    masked_count: int
    chunks_committed: int


@dataclass(frozen=True)
class RoundPublishOutcome:
    round_id: str
    deduplicated: bool
    lock_rev: int
    active_version: str
    weights: tuple[float, float, float, float]
    total_samples: int
    sample_count: int
    weight_delta: tuple[float, float, float, float]
