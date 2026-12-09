from __future__ import annotations

from dataclasses import dataclass, field


class BladeMaskError(ValueError):
    """Base error for blade-gap scaling and masking."""


class CalibrationMismatchError(BladeMaskError):
    """Raised when incoming feed frames do not match active calibration digest."""


@dataclass(frozen=True)
class ScaledStationFeature:
    sample_id: str
    frame_seq: int
    station_id: str
    blade_index: int
    rpm: float
    rpm_band: str
    clearance_z: float
    amp_z: float
    harmonic_z: float
    flutter_label: float
    weight: float
    active_mask: bool
    calibration_rev: str
    config_digest: str

    def sort_key(self) -> tuple[str, int, int, str]:
        return (self.station_id, self.blade_index, self.frame_seq, self.sample_id)

    def feature_vector(self) -> tuple[float, float, float, float]:
        if not self.active_mask or self.weight == 0.0:
            return (0.0, 0.0, 0.0, 0.0)
        return (1.0, self.clearance_z, self.amp_z, self.harmonic_z)


@dataclass(frozen=True)
class ChannelMomentSummary:
    channel_name: str
    active_count: int
    masked_count: int
    mean: float
    variance: float
    std: float
    min_value: float
    max_value: float
    all_masked: bool
    zero_variance: bool

    def normalize_value(self, value: float, variance_floor: float = 1e-12) -> float:
        if self.all_masked or self.active_count == 0:
            return 0.0
        if self.zero_variance or self.variance <= variance_floor:
            return 0.0
        denom = (self.variance + variance_floor) ** 0.5
        if denom <= 0.0:
            return 0.0
        return (value - self.mean) / denom


@dataclass(frozen=True)
class MaskedScaleBatch:
    features: tuple[ScaledStationFeature, ...]
    active_count: int
    masked_count: int
    all_masked: bool
    clearance_moment: ChannelMomentSummary
    amp_moment: ChannelMomentSummary
    harmonic_moment: ChannelMomentSummary
    calibration_rev: str
    config_digest: str
    station_active_counts: dict[str, int] = field(default_factory=dict)
