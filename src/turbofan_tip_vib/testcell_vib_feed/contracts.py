from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

DEFAULT_MISSING_SENTINELS: tuple[float, ...] = (-9999.0, -999.0, 999999.0)
DEFAULT_RPM_BAND_EDGES: tuple[float, float, float, float] = (2000.0, 5500.0, 9200.0, 13500.0)


@dataclass(frozen=True)
class StationFrame:
    sample_id: str
    frame_seq: int
    station_id: str
    blade_index: int
    rpm: float
    capture_ts_ms: int
    tip_clearance_um: float
    vib_amp_um: float
    harmonic_db: float
    flutter_label: float = 0.0
    probe_online: bool = True
    is_padding: bool = False

    def sort_key(self) -> tuple[str, int, int, str]:
        return (self.station_id, self.blade_index, self.frame_seq, self.sample_id)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "StationFrame":
        return cls(
            sample_id=str(raw["sample_id"]),
            frame_seq=int(raw["frame_seq"]),
            station_id=str(raw["station_id"]),
            blade_index=int(raw["blade_index"]),
            rpm=float(raw["rpm"]),
            capture_ts_ms=int(raw["capture_ts_ms"]),
            tip_clearance_um=float(raw["tip_clearance_um"]),
            vib_amp_um=float(raw["vib_amp_um"]),
            harmonic_db=float(raw["harmonic_db"]),
            flutter_label=float(raw.get("flutter_label", 0.0)),
            probe_online=bool(raw.get("probe_online", True)),
            is_padding=bool(raw.get("is_padding", False)),
        )


@dataclass(frozen=True)
class StridedDaqBuffer:
    data: tuple[float, ...]
    num_stations: int
    num_channels: int
    row_stride: int
    col_stride: int
    offset: int = 0
    station_ids: tuple[str, ...] = ()
    frame_seq: int = 1
    rpm: float = 8400.0
    capture_ts_ms: int = 1000


@dataclass(frozen=True)
class FeedFrame:
    sample_id: str
    frame_seq: int
    station_id: str
    blade_index: int
    rpm: float
    rpm_band: str
    capture_ts_ms: int
    tip_clearance_um: float
    vib_amp_um: float
    harmonic_db: float
    flutter_label: float
    active_mask: bool
    mask_reason: str
    calibration_rev: str
    config_digest: str

    def sort_key(self) -> tuple[str, int, int, str]:
        return (self.station_id, self.blade_index, self.frame_seq, self.sample_id)


@dataclass(frozen=True)
class FeedBatchReport:
    frames: tuple[FeedFrame, ...]
    total_count: int
    active_count: int
    masked_count: int
    future_fenced_count: int
    calibration_rev: str
    config_digest: str
    reason_counts: dict[str, int] = field(default_factory=dict)
