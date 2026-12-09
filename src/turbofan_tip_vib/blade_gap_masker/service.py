from __future__ import annotations

import math
from decimal import Decimal, getcontext
from typing import Iterable, Sequence

from turbofan_tip_vib.blade_gap_masker.contracts import (
    CalibrationMismatchError,
    ChannelMomentSummary,
    MaskedScaleBatch,
    ScaledStationFeature,
)
from turbofan_tip_vib.hangar_wal_store.contracts import CalibrationVersion
from turbofan_tip_vib.testcell_vib_feed.contracts import FeedFrame

getcontext().prec = 28


class BladeGapMaskerService:
    """Masks blind-zone/padding probes and computes offset-safe blade-tip scaling."""

    def __init__(self) -> None:
        self._active_digest: str | None = None
        self._station_diagnostics: dict[str, dict[str, float]] = {}

    def sync_calibration_digest(self, calibration: CalibrationVersion) -> bool:
        """Reset cached per-station diagnostics whenever calibration digest changes."""
        if self._active_digest != calibration.config_digest:
            self._active_digest = calibration.config_digest
            self._station_diagnostics.clear()
            return True
        return False

    def cached_station_snapshot(self, config_digest: str) -> dict[str, dict[str, float]]:
        if config_digest != self._active_digest:
            return {}
        return {k: dict(v) for k, v in self._station_diagnostics.items()}

    def compute_channel_moments(
        self,
        channel_name: str,
        values: Sequence[float],
        masks: Sequence[bool],
        variance_floor: float = 1e-12,
    ) -> ChannelMomentSummary:
        """Compute offset-immune single-pass moments strictly over active_mask=True entries."""
        if len(values) != len(masks):
            raise ValueError("values and masks must have equal length")

        active_count = 0
        masked_count = 0
        anchor: Decimal | None = None
        shifted_sum = Decimal("0")
        shifted_sq_sum = Decimal("0")
        min_val = math.inf
        max_val = -math.inf

        for raw_val, is_active in zip(values, masks):
            if not is_active or not math.isfinite(raw_val):
                masked_count += 1
                continue
            active_count += 1
            if raw_val < min_val:
                min_val = raw_val
            if raw_val > max_val:
                max_val = raw_val
            d_val = Decimal(str(raw_val))
            if anchor is None:
                anchor = d_val
            delta = d_val - anchor
            shifted_sum += delta
            shifted_sq_sum += delta * delta

        if active_count == 0 or anchor is None:
            return ChannelMomentSummary(
                channel_name=channel_name,
                active_count=0,
                masked_count=masked_count,
                mean=0.0,
                variance=0.0,
                std=0.0,
                min_value=0.0,
                max_value=0.0,
                all_masked=True,
                zero_variance=True,
            )

        n_dec = Decimal(active_count)
        shifted_mean = shifted_sum / n_dec
        mean_dec = anchor + shifted_mean
        raw_var_dec = (shifted_sq_sum / n_dec) - (shifted_mean * shifted_mean)
        if raw_var_dec < Decimal("0"):
            raw_var_dec = Decimal("0")
        variance = float(raw_var_dec)
        zero_var = variance <= variance_floor
        std = 0.0 if zero_var else math.sqrt(variance + variance_floor)

        return ChannelMomentSummary(
            channel_name=channel_name,
            active_count=active_count,
            masked_count=masked_count,
            mean=float(mean_dec),
            variance=0.0 if zero_var else variance,
            std=std,
            min_value=float(min_val),
            max_value=float(max_val),
            all_masked=False,
            zero_variance=zero_var,
        )

    def _safe_scale(self, value: float, nominal: float, scale: float, floor: float) -> float:
        denom = max(abs(scale), math.sqrt(max(floor, 0.0)))
        if denom <= 0.0 or not math.isfinite(value):
            return 0.0
        return (value - nominal) / denom

    def scale_and_mask_batch(
        self,
        frames: Iterable[FeedFrame],
        calibration: CalibrationVersion,
    ) -> MaskedScaleBatch:
        self.sync_calibration_digest(calibration)
        frame_list = list(frames)
        for frame in frame_list:
            if (
                frame.calibration_rev != calibration.version_id
                or frame.config_digest != calibration.config_digest
            ):
                raise CalibrationMismatchError(
                    f"frame {frame.sample_id} bound to {frame.calibration_rev}/{frame.config_digest}, "
                    f"expected {calibration.version_id}/{calibration.config_digest}"
                )

        clearances = [f.tip_clearance_um for f in frame_list]
        amps = [f.vib_amp_um for f in frame_list]
        harmonics = [f.harmonic_db for f in frame_list]
        masks = [f.active_mask for f in frame_list]

        c_moment = self.compute_channel_moments("tip_clearance_um", clearances, masks, calibration.variance_floor)
        a_moment = self.compute_channel_moments("vib_amp_um", amps, masks, calibration.variance_floor)
        h_moment = self.compute_channel_moments("harmonic_db", harmonics, masks, calibration.variance_floor)

        scaled: list[ScaledStationFeature] = []
        station_counts: dict[str, int] = {}
        active_count = 0

        for frame in frame_list:
            if frame.active_mask:
                active_count += 1
                station_counts[frame.station_id] = station_counts.get(frame.station_id, 0) + 1
                c_z = self._safe_scale(
                    frame.tip_clearance_um,
                    calibration.nominal_clearance_um,
                    calibration.clearance_scale_um,
                    calibration.variance_floor,
                )
                a_z = self._safe_scale(
                    frame.vib_amp_um,
                    calibration.nominal_amp_um,
                    calibration.amp_scale_um,
                    calibration.variance_floor,
                )
                h_z = self._safe_scale(
                    frame.harmonic_db,
                    calibration.nominal_harmonic_db,
                    calibration.harmonic_scale_db,
                    calibration.variance_floor,
                )
                weight = 1.0
                label = float(frame.flutter_label)
            else:
                c_z = 0.0
                a_z = 0.0
                h_z = 0.0
                weight = 0.0
                label = 0.0

            scaled.append(
                ScaledStationFeature(
                    sample_id=frame.sample_id,
                    frame_seq=frame.frame_seq,
                    station_id=frame.station_id,
                    blade_index=frame.blade_index,
                    rpm=frame.rpm,
                    rpm_band=frame.rpm_band,
                    clearance_z=c_z,
                    amp_z=a_z,
                    harmonic_z=h_z,
                    flutter_label=label,
                    weight=weight,
                    active_mask=frame.active_mask,
                    calibration_rev=calibration.version_id,
                    config_digest=calibration.config_digest,
                )
            )

        for st_id, cnt in station_counts.items():
            prev = self._station_diagnostics.get(st_id, {"active_samples": 0.0})
            prev["active_samples"] = prev["active_samples"] + float(cnt)
            prev["last_amp_mean"] = a_moment.mean
            self._station_diagnostics[st_id] = prev

        total = len(scaled)
        return MaskedScaleBatch(
            features=tuple(scaled),
            active_count=active_count,
            masked_count=total - active_count,
            all_masked=(active_count == 0),
            clearance_moment=c_moment,
            amp_moment=a_moment,
            harmonic_moment=h_moment,
            calibration_rev=calibration.version_id,
            config_digest=calibration.config_digest,
            station_active_counts=station_counts,
        )

    def normalize_offset_batch(
        self,
        values: Sequence[float],
        masks: Sequence[bool],
        variance_floor: float = 1e-12,
    ) -> tuple[tuple[float, ...], ChannelMomentSummary]:
        """Standardize active readings while guaranteeing zero output for masked slots."""
        summary = self.compute_channel_moments("offset_channel", values, masks, variance_floor)
        out = tuple(
            summary.normalize_value(v, variance_floor) if m else 0.0
            for v, m in zip(values, masks)
        )
        return out, summary
