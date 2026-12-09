from __future__ import annotations

import math
from contextlib import contextmanager
from decimal import Decimal, ROUND_HALF_EVEN, localcontext
from typing import Iterable, Iterator, Sequence

from turbofan_tip_vib.blade_gap_masker.contracts import ScaledStationFeature
from turbofan_tip_vib.flutter_shard_sum.contracts import (
    ShardAccumulator,
    ShardDigestConflictError,
    ShardReductionError,
    build_payload_digest,
)

REDUCTION_DECIMAL_PREC = 34


@contextmanager
def _reduction_ctx() -> Iterator[None]:
    """Pin Decimal precision for reductions; the default context is thread-local."""
    with localcontext() as ctx:
        ctx.prec = REDUCTION_DECIMAL_PREC
        yield
QUANT_STEP = Decimal("1e-12")


def _to_dec(val: float) -> Decimal:
    if not math.isfinite(val):
        raise ShardReductionError(f"non-finite value encountered during shard reduction: {val}")
    return Decimal(str(val))


class FlutterShardSumService:
    """Deterministically reduces blade-tip station features across micro-batches and shards."""

    def canonicalize_features(
        self, features: Iterable[ScaledStationFeature]
    ) -> tuple[ScaledStationFeature, ...]:
        ordered = sorted(features, key=lambda item: item.sort_key())
        return tuple(ordered)

    def reduce_shard(
        self,
        features: Iterable[ScaledStationFeature],
        model_weights: Sequence[float],
        shard_id: str = "shard-0",
        calibration_rev: str = "",
        config_digest: str = "",
    ) -> ShardAccumulator:
        if len(model_weights) != 4:
            raise ShardReductionError("model_weights must contain exactly 4 parameters")

        with _reduction_ctx():
            return self._reduce_shard_inner(features, model_weights, shard_id, calibration_rev, config_digest)

    def _reduce_shard_inner(
        self,
        features: Iterable[ScaledStationFeature],
        model_weights: Sequence[float],
        shard_id: str,
        calibration_rev: str,
        config_digest: str,
    ) -> ShardAccumulator:
        w_dec = tuple(_to_dec(float(v)) for v in model_weights)
        ordered = self.canonicalize_features(features)

        if not ordered:
            return ShardAccumulator(
                shard_id=shard_id,
                calibration_rev=calibration_rev,
                config_digest=config_digest,
                active_count=0,
                masked_count=0,
                sum_bias=Decimal("0"),
                sum_clearance_z=Decimal("0"),
                sum_amp_z=Decimal("0"),
                sum_harmonic_z=Decimal("0"),
                sum_label=Decimal("0"),
                sum_rpm=Decimal("0"),
                grad_bias=Decimal("0"),
                grad_clearance=Decimal("0"),
                grad_amp=Decimal("0"),
                grad_harmonic=Decimal("0"),
                station_counts={},
                canonical_digest=build_payload_digest({"shard_id": shard_id, "active": 0}),
            )

        rev = calibration_rev or ordered[0].calibration_rev
        digest = config_digest or ordered[0].config_digest

        active_count = 0
        masked_count = 0
        sum_b = Decimal("0")
        sum_c = Decimal("0")
        sum_a = Decimal("0")
        sum_h = Decimal("0")
        sum_y = Decimal("0")
        sum_rpm = Decimal("0")
        g_b = Decimal("0")
        g_c = Decimal("0")
        g_a = Decimal("0")
        g_h = Decimal("0")
        station_counts: dict[str, int] = {}
        active_keys: list[tuple[str, int, int, str]] = []

        for feat in ordered:
            if feat.calibration_rev != rev or feat.config_digest != digest:
                raise ShardDigestConflictError(
                    f"mixed calibration inside shard {shard_id}: "
                    f"{feat.calibration_rev}/{feat.config_digest} != {rev}/{digest}"
                )
            if not feat.active_mask or feat.weight == 0.0:
                masked_count += 1
                continue

            active_count += 1
            active_keys.append(feat.sort_key())
            station_counts[feat.station_id] = station_counts.get(feat.station_id, 0) + 1

            wt = _to_dec(feat.weight)
            x_b = Decimal("1")
            x_c = _to_dec(feat.clearance_z)
            x_a = _to_dec(feat.amp_z)
            x_h = _to_dec(feat.harmonic_z)
            y = _to_dec(feat.flutter_label)
            rpm = _to_dec(feat.rpm)

            sum_b += wt * x_b
            sum_c += wt * x_c
            sum_a += wt * x_a
            sum_h += wt * x_h
            sum_y += wt * y
            sum_rpm += wt * rpm

            pred = w_dec[0] * x_b + w_dec[1] * x_c + w_dec[2] * x_a + w_dec[3] * x_h
            err = (pred - y) * wt
            g_b += err * x_b
            g_c += err * x_c
            g_a += err * x_a
            g_h += err * x_h

        canon_digest = build_payload_digest(
            {
                "rev": rev,
                "digest": digest,
                "active_count": active_count,
                "keys": [list(k) for k in active_keys],
                "sum_c": str(sum_c.quantize(QUANT_STEP, rounding=ROUND_HALF_EVEN)),
                "sum_a": str(sum_a.quantize(QUANT_STEP, rounding=ROUND_HALF_EVEN)),
                "sum_h": str(sum_h.quantize(QUANT_STEP, rounding=ROUND_HALF_EVEN)),
            }
        )

        return ShardAccumulator(
            shard_id=shard_id,
            calibration_rev=rev,
            config_digest=digest,
            active_count=active_count,
            masked_count=masked_count,
            sum_bias=sum_b,
            sum_clearance_z=sum_c,
            sum_amp_z=sum_a,
            sum_harmonic_z=sum_h,
            sum_label=sum_y,
            sum_rpm=sum_rpm,
            grad_bias=g_b,
            grad_clearance=g_c,
            grad_amp=g_a,
            grad_harmonic=g_h,
            station_counts=station_counts,
            canonical_digest=canon_digest,
        )

    def merge_shards(
        self,
        shards: Sequence[ShardAccumulator],
        target_shard_id: str = "merged",
    ) -> ShardAccumulator:
        if not shards:
            raise ShardReductionError("cannot merge empty shard sequence")

        with _reduction_ctx():
            return self._merge_shards_inner(shards, target_shard_id)

    def _merge_shards_inner(
        self,
        shards: Sequence[ShardAccumulator],
        target_shard_id: str,
    ) -> ShardAccumulator:
        non_empty = [s for s in shards if s.calibration_rev or s.active_count > 0 or s.masked_count > 0]
        anchor = non_empty[0] if non_empty else shards[0]
        rev = anchor.calibration_rev
        digest = anchor.config_digest

        ordered_shards = sorted(shards, key=lambda s: s.shard_id)
        active_count = 0
        masked_count = 0
        sum_b = Decimal("0")
        sum_c = Decimal("0")
        sum_a = Decimal("0")
        sum_h = Decimal("0")
        sum_y = Decimal("0")
        sum_rpm = Decimal("0")
        g_b = Decimal("0")
        g_c = Decimal("0")
        g_a = Decimal("0")
        g_h = Decimal("0")
        merged_stations: dict[str, int] = {}

        for shard in ordered_shards:
            if (shard.calibration_rev and rev and shard.calibration_rev != rev) or (
                shard.config_digest and digest and shard.config_digest != digest
            ):
                raise ShardDigestConflictError(
                    f"shard {shard.shard_id} calibration {shard.calibration_rev}/{shard.config_digest} "
                    f"conflicts with {rev}/{digest}"
                )
            active_count += shard.active_count
            masked_count += shard.masked_count
            sum_b += shard.sum_bias
            sum_c += shard.sum_clearance_z
            sum_a += shard.sum_amp_z
            sum_h += shard.sum_harmonic_z
            sum_y += shard.sum_label
            sum_rpm += shard.sum_rpm
            g_b += shard.grad_bias
            g_c += shard.grad_clearance
            g_a += shard.grad_amp
            g_h += shard.grad_harmonic
            for st_id, cnt in shard.station_counts.items():
                merged_stations[st_id] = merged_stations.get(st_id, 0) + cnt

        merged_digest = build_payload_digest(
            {
                "rev": rev,
                "digest": digest,
                "active_count": active_count,
                "sum_c": str(sum_c.quantize(QUANT_STEP, rounding=ROUND_HALF_EVEN)),
                "sum_a": str(sum_a.quantize(QUANT_STEP, rounding=ROUND_HALF_EVEN)),
                "sum_h": str(sum_h.quantize(QUANT_STEP, rounding=ROUND_HALF_EVEN)),
            }
        )

        return ShardAccumulator(
            shard_id=target_shard_id,
            calibration_rev=rev,
            config_digest=digest,
            active_count=active_count,
            masked_count=masked_count,
            sum_bias=sum_b,
            sum_clearance_z=sum_c,
            sum_amp_z=sum_a,
            sum_harmonic_z=sum_h,
            sum_label=sum_y,
            sum_rpm=sum_rpm,
            grad_bias=g_b,
            grad_clearance=g_c,
            grad_amp=g_a,
            grad_harmonic=g_h,
            station_counts=merged_stations,
            canonical_digest=merged_digest,
        )

    def reduce_exact_decimal_sum(
        self, values: Sequence[float], masks: Sequence[bool], quantum: str = "1e-9"
    ) -> float:
        """Exact Decimal accumulation over masked readings without cumulative float drift."""
        if len(values) != len(masks):
            raise ShardReductionError("values and masks length mismatch")
        q = Decimal(quantum)
        total = Decimal("0")
        with _reduction_ctx():
            for val, active in zip(values, masks):
                if not active or not math.isfinite(val):
                    continue
                total += Decimal(str(val))
        return float(total.quantize(q, rounding=ROUND_HALF_EVEN))
