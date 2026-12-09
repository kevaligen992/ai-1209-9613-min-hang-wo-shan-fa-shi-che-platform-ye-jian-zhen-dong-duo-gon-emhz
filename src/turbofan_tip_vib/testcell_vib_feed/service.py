from __future__ import annotations

import math
from typing import Iterable, Sequence

from turbofan_tip_vib.hangar_wal_store.contracts import CalibrationVersion
from turbofan_tip_vib.testcell_vib_feed.contracts import (
    DEFAULT_MISSING_SENTINELS,
    DEFAULT_RPM_BAND_EDGES,
    FeedBatchReport,
    FeedFrame,
    StationFrame,
    StridedDaqBuffer,
)


class TestcellVibFeedService:
    """Ingests test-cell sensor frames, slices RPM bands, and enforces masks/time fences."""

    def __init__(
        self,
        missing_sentinels: Sequence[float] = DEFAULT_MISSING_SENTINELS,
        rpm_band_edges: Sequence[float] = DEFAULT_RPM_BAND_EDGES,
    ) -> None:
        self._sentinels = tuple(float(v) for v in missing_sentinels)
        self._edges = tuple(float(v) for v in rpm_band_edges)
        if len(self._edges) != 4:
            raise ValueError("rpm_band_edges must contain 4 boundary thresholds")

    def classify_rpm_band(self, rpm: float) -> str:
        if not math.isfinite(rpm):
            return "invalid"
        if rpm < self._edges[0]:
            return "sub_idle"
        if rpm < self._edges[1]:
            return "idle"
        if rpm < self._edges[2]:
            return "climb"
        if rpm < self._edges[3]:
            return "cruise"
        return "takeoff"

    def _is_sentinel_or_nonfinite(self, value: float) -> bool:
        if not math.isfinite(value):
            return True
        return any(abs(value - s) <= 1e-9 for s in self._sentinels)

    def _evaluate_mask(self, raw: StationFrame, window_cutoff_ms: int) -> tuple[bool, str]:
        if raw.is_padding:
            return False, "padding_slot"
        if not raw.probe_online:
            return False, "blind_zone_offline"
        if raw.capture_ts_ms > window_cutoff_ms:
            return False, "future_window_fence"
        if (
            self._is_sentinel_or_nonfinite(raw.tip_clearance_um)
            or self._is_sentinel_or_nonfinite(raw.vib_amp_um)
            or self._is_sentinel_or_nonfinite(raw.harmonic_db)
            or not math.isfinite(raw.rpm)
            or not math.isfinite(raw.flutter_label)
        ):
            return False, "missing_sentinel"
        if raw.rpm < 0.0:
            return False, "negative_rpm"
        return True, "valid"

    def ingest_frames(
        self,
        frames: Iterable[StationFrame],
        calibration: CalibrationVersion,
        window_cutoff_ms: int,
        retracted_seqs: set[int] | None = None,
    ) -> FeedBatchReport:
        retracted = retracted_seqs or set()
        normalized: list[FeedFrame] = []
        reason_counts: dict[str, int] = {}
        active_count = 0
        future_fenced_count = 0

        for raw in frames:
            if raw.frame_seq in retracted:
                active, reason = False, "retracted_frame"
            else:
                active, reason = self._evaluate_mask(raw, window_cutoff_ms)

            if reason == "future_window_fence":
                future_fenced_count += 1
            if active:
                active_count += 1

            reason_counts[reason] = reason_counts.get(reason, 0) + 1
            band = self.classify_rpm_band(raw.rpm)
            normalized.append(
                FeedFrame(
                    sample_id=raw.sample_id,
                    frame_seq=raw.frame_seq,
                    station_id=raw.station_id,
                    blade_index=raw.blade_index,
                    rpm=float(raw.rpm) if math.isfinite(raw.rpm) else 0.0,
                    rpm_band=band,
                    capture_ts_ms=raw.capture_ts_ms,
                    tip_clearance_um=float(raw.tip_clearance_um) if active else 0.0,
                    vib_amp_um=float(raw.vib_amp_um) if active else 0.0,
                    harmonic_db=float(raw.harmonic_db) if active else 0.0,
                    flutter_label=float(raw.flutter_label) if active else 0.0,
                    active_mask=active,
                    mask_reason=reason,
                    calibration_rev=calibration.version_id,
                    config_digest=calibration.config_digest,
                )
            )

        total = len(normalized)
        return FeedBatchReport(
            frames=tuple(normalized),
            total_count=total,
            active_count=active_count,
            masked_count=total - active_count,
            future_fenced_count=future_fenced_count,
            calibration_rev=calibration.version_id,
            config_digest=calibration.config_digest,
            reason_counts=reason_counts,
        )

    def extract_strided_station_matrix(self, buf: StridedDaqBuffer) -> tuple[StationFrame, ...]:
        """Resolve contiguous or transposed/strided DAQ buffers into canonical StationFrames."""
        if buf.num_channels < 4:
            raise ValueError("strided DAQ buffer requires at least 4 channels per station")
        station_names = buf.station_ids or tuple(f"ST-{i + 1:02d}" for i in range(buf.num_stations))
        if len(station_names) != buf.num_stations:
            raise ValueError("station_ids length must match num_stations")

        extracted: list[StationFrame] = []
        for s_idx in range(buf.num_stations):
            row_base = buf.offset + s_idx * buf.row_stride
            vals: list[float] = []
            for c_idx in range(buf.num_channels):
                flat_idx = row_base + c_idx * buf.col_stride
                if flat_idx < 0 or flat_idx >= len(buf.data):
                    raise IndexError(
                        f"strided index {flat_idx} out of bounds for buffer length {len(buf.data)}"
                    )
                vals.append(float(buf.data[flat_idx]))
            blade_index = int(round(vals[0]))
            tip_clearance = vals[1]
            vib_amp = vals[2]
            harmonic_db = vals[3]
            flutter_label = vals[4] if buf.num_channels >= 5 else 0.0
            online_flag = vals[5] > 0.5 if buf.num_channels >= 6 else True
            extracted.append(
                StationFrame(
                    sample_id=f"{station_names[s_idx]}-f{buf.frame_seq}-b{blade_index}",
                    frame_seq=buf.frame_seq,
                    station_id=station_names[s_idx],
                    blade_index=blade_index,
                    rpm=buf.rpm,
                    capture_ts_ms=buf.capture_ts_ms,
                    tip_clearance_um=tip_clearance,
                    vib_amp_um=vib_amp,
                    harmonic_db=harmonic_db,
                    flutter_label=flutter_label,
                    probe_online=online_flag,
                    is_padding=False,
                )
            )
        return tuple(extracted)

    def slice_rpm_window(
        self,
        frames: Sequence[FeedFrame],
        min_rpm: float,
        max_rpm: float,
        include_masked: bool = False,
    ) -> tuple[FeedFrame, ...]:
        selected = [
            f
            for f in frames
            if (include_masked or f.active_mask) and (min_rpm <= f.rpm <= max_rpm)
        ]
        selected.sort(key=lambda item: item.sort_key())
        return tuple(selected)

    def split_micro_batches(
        self, frames: Sequence[FeedFrame], batch_size: int
    ) -> tuple[tuple[FeedFrame, ...], ...]:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if not frames:
            return ()
        return tuple(
            tuple(frames[start : start + batch_size])
            for start in range(0, len(frames), batch_size)
        )
