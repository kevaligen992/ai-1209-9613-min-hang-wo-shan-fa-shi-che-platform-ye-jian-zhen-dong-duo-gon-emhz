from __future__ import annotations

import math
from decimal import Decimal
from typing import Sequence

from turbofan_tip_vib.flutter_shard_sum.contracts import ShardAccumulator
from turbofan_tip_vib.hangar_wal_store.contracts import CalibrationVersion
from turbofan_tip_vib.rotor_grad_accum.contracts import (
    GradientAccumError,
    OptimizerStepResult,
    RotorGradientBucket,
    StaleAccumulatorError,
)


class RotorGradAccumService:
    """Accumulates micro-batch flutter gradients, enforces calibration affinity, and schedules steps."""

    def __init__(self) -> None:
        self._buckets: dict[str, RotorGradientBucket] = {}
        self._active_digest: str | None = None

    def sync_calibration(self, calibration: CalibrationVersion) -> int:
        """Isolate and purge buckets created under superseded calibration digests."""
        if self._active_digest == calibration.config_digest:
            return 0
        purged = 0
        for b_id in list(self._buckets.keys()):
            if self._buckets[b_id].config_digest != calibration.config_digest:
                del self._buckets[b_id]
                purged += 1
        self._active_digest = calibration.config_digest
        return purged

    def active_bucket_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._buckets.keys()))

    def open_bucket(self, bucket_id: str, calibration: CalibrationVersion) -> RotorGradientBucket:
        self.sync_calibration(calibration)
        bucket = RotorGradientBucket(
            bucket_id=bucket_id,
            calibration_rev=calibration.version_id,
            config_digest=calibration.config_digest,
            active_count=0,
            masked_count=0,
            grad_sum_bias=Decimal("0"),
            grad_sum_clearance=Decimal("0"),
            grad_sum_amp=Decimal("0"),
            grad_sum_harmonic=Decimal("0"),
            rpm_sum=Decimal("0"),
            micro_batches_folded=0,
        )
        self._buckets[bucket_id] = bucket
        return bucket

    def fold_shard(
        self,
        bucket_id: str,
        shard: ShardAccumulator,
        calibration: CalibrationVersion,
    ) -> RotorGradientBucket:
        if shard.calibration_rev and (
            shard.calibration_rev != calibration.version_id
            or shard.config_digest != calibration.config_digest
        ):
            raise StaleAccumulatorError(
                f"shard {shard.shard_id} belongs to stale calibration {shard.calibration_rev}/{shard.config_digest}, "
                f"active is {calibration.version_id}/{calibration.config_digest}"
            )
        existing = self._buckets.get(bucket_id)
        if existing is None:
            existing = self.open_bucket(bucket_id, calibration)
        elif (
            existing.calibration_rev != calibration.version_id
            or existing.config_digest != calibration.config_digest
        ):
            raise StaleAccumulatorError(
                f"bucket {bucket_id} bound to stale calibration {existing.calibration_rev}/{existing.config_digest}"
            )

        updated = RotorGradientBucket(
            bucket_id=bucket_id,
            calibration_rev=calibration.version_id,
            config_digest=calibration.config_digest,
            active_count=existing.active_count + shard.active_count,
            masked_count=existing.masked_count + shard.masked_count,
            grad_sum_bias=existing.grad_sum_bias + shard.grad_bias,
            grad_sum_clearance=existing.grad_sum_clearance + shard.grad_clearance,
            grad_sum_amp=existing.grad_sum_amp + shard.grad_amp,
            grad_sum_harmonic=existing.grad_sum_harmonic + shard.grad_harmonic,
            rpm_sum=existing.rpm_sum + shard.sum_rpm,
            micro_batches_folded=existing.micro_batches_folded + 1,
        )
        self._buckets[bucket_id] = updated
        return updated

    def compute_rpm_decayed_lr(self, mean_rpm: float, calibration: CalibrationVersion) -> float:
        safe_rpm = max(0.0, float(mean_rpm)) if math.isfinite(mean_rpm) else 0.0
        denom = 1.0 + max(0.0, float(calibration.rpm_decay_rate)) * safe_rpm
        return float(calibration.base_lr) / denom

    def clip_gradient_vector(
        self, grad: tuple[float, float, float, float], max_norm: float
    ) -> tuple[tuple[float, float, float, float], float, float, bool]:
        if max_norm <= 0.0:
            raise GradientAccumError("grad_clip_norm must be positive")
        raw_norm = math.sqrt(sum(g * g for g in grad))
        if not math.isfinite(raw_norm):
            return (0.0, 0.0, 0.0, 0.0), 0.0, 0.0, True
        if raw_norm <= max_norm or raw_norm == 0.0:
            return grad, raw_norm, raw_norm, False
        scale = max_norm / raw_norm
        clipped = (grad[0] * scale, grad[1] * scale, grad[2] * scale, grad[3] * scale)
        clipped_norm = math.sqrt(sum(g * g for g in clipped))
        return clipped, raw_norm, clipped_norm, True

    def compute_step(
        self,
        bucket: RotorGradientBucket,
        current_weights: Sequence[float],
        calibration: CalibrationVersion,
    ) -> OptimizerStepResult:
        """Pure step computation over an accumulated bucket (no shared-state mutation).

        Used both by ``finalize_step`` (in-memory buckets) and by the same-round
        continuation path, which reconstructs a bucket from persisted session sums.
        """
        if len(current_weights) != 4:
            raise GradientAccumError("current_weights must have 4 elements")
        if (
            bucket.calibration_rev != calibration.version_id
            or bucket.config_digest != calibration.config_digest
        ):
            raise StaleAccumulatorError(
                f"cannot finalize bucket {bucket.bucket_id} with stale digest {bucket.config_digest}"
            )

        w0 = (
            float(current_weights[0]),
            float(current_weights[1]),
            float(current_weights[2]),
            float(current_weights[3]),
        )

        if bucket.active_count <= 0:
            return OptimizerStepResult(
                calibration_rev=calibration.version_id,
                config_digest=calibration.config_digest,
                active_count=0,
                masked_count=bucket.masked_count,
                raw_grad_norm=0.0,
                clipped_grad_norm=0.0,
                was_clipped=False,
                effective_lr=self.compute_rpm_decayed_lr(0.0, calibration),
                mean_rpm=0.0,
                weight_delta=(0.0, 0.0, 0.0, 0.0),
                updated_weights=w0,
                skipped_empty=True,
            )

        mean_grad = bucket.mean_gradient()
        mean_rpm = bucket.mean_rpm()
        lr = self.compute_rpm_decayed_lr(mean_rpm, calibration)
        clipped_grad, raw_norm, clipped_norm, was_clipped = self.clip_gradient_vector(
            mean_grad, calibration.grad_clip_norm
        )
        delta = (
            -lr * clipped_grad[0],
            -lr * clipped_grad[1],
            -lr * clipped_grad[2],
            -lr * clipped_grad[3],
        )
        updated = (
            w0[0] + delta[0],
            w0[1] + delta[1],
            w0[2] + delta[2],
            w0[3] + delta[3],
        )
        return OptimizerStepResult(
            calibration_rev=calibration.version_id,
            config_digest=calibration.config_digest,
            active_count=bucket.active_count,
            masked_count=bucket.masked_count,
            raw_grad_norm=raw_norm,
            clipped_grad_norm=clipped_norm,
            was_clipped=was_clipped,
            effective_lr=lr,
            mean_rpm=mean_rpm,
            weight_delta=delta,
            updated_weights=updated,
            skipped_empty=False,
        )

    def finalize_step(
        self,
        bucket_id: str,
        current_weights: Sequence[float],
        calibration: CalibrationVersion,
    ) -> OptimizerStepResult:
        if len(current_weights) != 4:
            raise GradientAccumError("current_weights must have 4 elements")
        bucket = self._buckets.get(bucket_id)
        if bucket is None:
            raise GradientAccumError(f"accumulator bucket {bucket_id} not found")
        result = self.compute_step(bucket, current_weights, calibration)
        del self._buckets[bucket_id]
        return result
