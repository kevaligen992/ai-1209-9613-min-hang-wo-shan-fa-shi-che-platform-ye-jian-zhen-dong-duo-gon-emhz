from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class OutlierGateError(RuntimeError):
    """Base error for harmonic burst gating and admission checks."""


class StaleVersionGateError(OutlierGateError):
    """Raised when an update attempts admission under a superseded calibration digest."""


@dataclass(frozen=True)
class HarmonicWeightReport:
    station_ids: tuple[str, ...]
    probabilities: tuple[float, ...]
    log_partition: float
    max_logit: float
    all_masked: bool


@dataclass(frozen=True)
class StationGateDecision:
    station_id: str
    harmonic_z: float
    amp_z: float
    risk_weight: float
    damped: bool
    quarantined: bool
    reason: str


@dataclass(frozen=True)
class GateAdmissionResult:
    admitted: bool
    calibration_rev: str
    config_digest: str
    damped_stations: tuple[str, ...]
    quarantined_reasons: tuple[str, ...]
    harmonic_log_partition: float
    station_decisions: tuple[StationGateDecision, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "admitted": self.admitted,
            "calibration_rev": self.calibration_rev,
            "config_digest": self.config_digest,
            "damped_stations": list(self.damped_stations),
            "quarantined_reasons": list(self.quarantined_reasons),
            "harmonic_log_partition": self.harmonic_log_partition,
            "decision_count": len(self.station_decisions),
        }
