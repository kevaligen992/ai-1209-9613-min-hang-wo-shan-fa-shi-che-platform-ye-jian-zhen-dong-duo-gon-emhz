from __future__ import annotations

import json
import math
import random
import tempfile
import time
import tracemalloc
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any, Sequence

from turbofan_tip_vib.blade_gap_masker import BladeGapMaskerService
from turbofan_tip_vib.flutter_shard_sum import FlutterShardSumService, build_payload_digest
from turbofan_tip_vib.flutter_shard_sum.contracts import ShardAccumulator
from turbofan_tip_vib.hangar_wal_store import (
    BatchCommitRecord,
    CalibrationVersion,
    HangarWalStore,
    IdempotencyConflictError,
    LedgerSnapshot,
    QuarantineRecord,
    RetractionOutcome,
    RollbackOutcome,
    RoundAccumDelta,
    RoundConcurrencyConflictError,
    RoundPublishError,
    RoundSampleRecord,
    RoundSessionState,
)
from turbofan_tip_vib.harmonic_outlier_gate import HarmonicOutlierGateService
from turbofan_tip_vib.rotor_grad_accum import RotorGradAccumService
from turbofan_tip_vib.rotor_grad_accum.contracts import RotorGradientBucket
from turbofan_tip_vib.testcell_vib_feed import StationFrame, TestcellVibFeedService
from turbofan_tip_vib.tip_order_replay import LinearBenchReport, TipOrderReplayService


@dataclass(frozen=True)
class IngestExecutionReport:
    idempotency_key: str
    deduplicated: bool
    admitted: bool
    calibration_rev: str
    lock_rev: int
    total_frames: int
    active_frames: int
    masked_frames: int
    future_fenced_frames: int
    damped_stations: tuple[str, ...]
    updated_weights: tuple[float, float, float, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "idempotency_key": self.idempotency_key,
            "deduplicated": self.deduplicated,
            "admitted": self.admitted,
            "calibration_rev": self.calibration_rev,
            "lock_rev": self.lock_rev,
            "total_frames": self.total_frames,
            "active_frames": self.active_frames,
            "masked_frames": self.masked_frames,
            "future_fenced_frames": self.future_fenced_frames,
            "damped_stations": list(self.damped_stations),
            "updated_weights": list(self.updated_weights),
        }


@dataclass(frozen=True)
class RoundChunkReport:
    round_id: str
    chunk_key: str
    deduplicated: bool
    accepted_samples: int
    duplicate_samples: int
    intra_chunk_duplicates: int
    active_count: int
    masked_count: int
    chunks_committed: int
    provisional_weights: tuple[float, float, float, float]
    flutter_verdict: str
    provisional: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "round_id": self.round_id,
            "chunk_key": self.chunk_key,
            "deduplicated": self.deduplicated,
            "accepted_samples": self.accepted_samples,
            "duplicate_samples": self.duplicate_samples,
            "intra_chunk_duplicates": self.intra_chunk_duplicates,
            "active_count": self.active_count,
            "masked_count": self.masked_count,
            "chunks_committed": self.chunks_committed,
            "provisional_weights": list(self.provisional_weights),
            "flutter_verdict": self.flutter_verdict,
            "provisional": self.provisional,
        }


@dataclass(frozen=True)
class RoundStatusReport:
    round_id: str
    status: str
    calibration_rev: str
    config_digest: str
    base_weights: tuple[float, float, float, float]
    open_lock_rev: int
    current_lock_rev: int
    expected_stations: tuple[str, ...]
    received_stations: tuple[str, ...]
    missing_stations: tuple[str, ...]
    active_count: int
    masked_count: int
    chunks_committed: int
    provisional_weights: tuple[float, float, float, float]
    weight_delta_preview: tuple[float, float, float, float]
    flutter: dict[str, Any]
    publishable: bool
    publish_block_reasons: tuple[str, ...]
    published_weights: tuple[float, float, float, float] | None
    publish_lock_rev: int | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "round_id": self.round_id,
            "status": self.status,
            "calibration_rev": self.calibration_rev,
            "config_digest": self.config_digest,
            "base_weights": list(self.base_weights),
            "open_lock_rev": self.open_lock_rev,
            "current_lock_rev": self.current_lock_rev,
            "expected_stations": list(self.expected_stations),
            "received_stations": list(self.received_stations),
            "missing_stations": list(self.missing_stations),
            "active_count": self.active_count,
            "masked_count": self.masked_count,
            "chunks_committed": self.chunks_committed,
            "provisional_weights": list(self.provisional_weights),
            "weight_delta_preview": list(self.weight_delta_preview),
            "flutter": self.flutter,
            "publishable": self.publishable,
            "publish_block_reasons": list(self.publish_block_reasons),
            "published_weights": list(self.published_weights) if self.published_weights is not None else None,
            "publish_lock_rev": self.publish_lock_rev,
        }


@dataclass(frozen=True)
class RoundPublishReport:
    round_id: str
    deduplicated: bool
    lock_rev: int
    active_version: str
    weights: tuple[float, float, float, float]
    weight_delta: tuple[float, float, float, float]
    total_samples: int
    sample_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "round_id": self.round_id,
            "deduplicated": self.deduplicated,
            "lock_rev": self.lock_rev,
            "active_version": self.active_version,
            "weights": list(self.weights),
            "weight_delta": list(self.weight_delta),
            "total_samples": self.total_samples,
            "sample_count": self.sample_count,
        }


def sample_payload_digest(frame: StationFrame) -> str:
    """Canonical per-sample digest; identical re-uploads hash identically, mutations do not."""
    return build_payload_digest(
        {
            "sample_id": frame.sample_id,
            "frame_seq": frame.frame_seq,
            "station_id": frame.station_id,
            "blade_index": frame.blade_index,
            "rpm": repr(frame.rpm),
            "capture_ts_ms": frame.capture_ts_ms,
            "tip_clearance_um": repr(frame.tip_clearance_um),
            "vib_amp_um": repr(frame.vib_amp_um),
            "harmonic_db": repr(frame.harmonic_db),
            "flutter_label": repr(frame.flutter_label),
            "probe_online": frame.probe_online,
            "is_padding": frame.is_padding,
        }
    )


class TestcellCoordinator:
    """Coordinates test-cell ingestion, deterministic reduction, gating, and WAL persistence."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        default_calibration: CalibrationVersion | None = None,
    ) -> None:
        self.store = HangarWalStore(db_path=db_path, default_calibration=default_calibration)
        self.feed = TestcellVibFeedService()
        self.masker = BladeGapMaskerService()
        self.reducer = FlutterShardSumService()
        self.accum = RotorGradAccumService()
        self.gate = HarmonicOutlierGateService()
        self.replay = TipOrderReplayService()

    def close(self) -> None:
        self.store.close()

    def snapshot(self) -> LedgerSnapshot:
        return self.store.get_ledger_snapshot()

    def list_calibrations(self) -> list[dict[str, object]]:
        return self.store.list_calibrations()

    def activate_calibration(
        self, calibration: CalibrationVersion, expected_lock_rev: int | None = None
    ) -> int:
        new_rev = self.store.register_calibration(
            calibration, activate=True, expected_lock_rev=expected_lock_rev
        )
        self.masker.sync_calibration_digest(calibration)
        self.accum.sync_calibration(calibration)
        self.gate.sync_ledger_version(self.store.get_ledger_snapshot())
        return new_rev

    def rollback_calibration(
        self, target_version: str, expected_lock_rev: int
    ) -> RollbackOutcome:
        outcome = self.store.rollback_calibration(target_version, expected_lock_rev)
        active_cal = self.store.get_active_calibration()
        self.masker.sync_calibration_digest(active_cal)
        self.accum.sync_calibration(active_cal)
        self.gate.sync_ledger_version(self.store.get_ledger_snapshot())
        return outcome

    def retract_late_frame(
        self, frame_seq: int, reason: str, expected_lock_rev: int
    ) -> RetractionOutcome:
        return self.store.retract_late_frame(frame_seq, reason, expected_lock_rev)

    def ingest_and_update(
        self,
        frames: Sequence[StationFrame],
        idempotency_key: str,
        window_cutoff_ms: int,
        batch_size: int = 8,
        expected_lock_rev: int | None = None,
    ) -> IngestExecutionReport:
        cal = self.store.get_active_calibration()
        snap = self.store.get_ledger_snapshot()
        lock_rev = snap.lock_rev if expected_lock_rev is None else expected_lock_rev

        retracted_seqs = {
            f.frame_seq for f in frames if self.store.is_frame_retracted(f.frame_seq)
        }
        feed_report = self.feed.ingest_frames(
            frames, cal, window_cutoff_ms=window_cutoff_ms, retracted_seqs=retracted_seqs
        )
        micro_batches = self.feed.split_micro_batches(feed_report.frames, max(1, batch_size))

        bucket_id = f"batch-{idempotency_key}"
        self.accum.open_bucket(bucket_id, cal)
        shards = []
        for idx, mb in enumerate(micro_batches):
            masked = self.masker.scale_and_mask_batch(mb, cal)
            shard = self.reducer.reduce_shard(
                masked.features,
                snap.weights,
                shard_id=f"{bucket_id}-{idx}",
                calibration_rev=cal.version_id,
                config_digest=cal.config_digest,
            )
            shards.append(shard)
            self.accum.fold_shard(bucket_id, shard, cal)

        merged_shard = (
            self.reducer.merge_shards(shards, target_shard_id=bucket_id)
            if shards
            else self.reducer.reduce_shard((), snap.weights, shard_id=bucket_id, calibration_rev=cal.version_id, config_digest=cal.config_digest)
        )
        step_result = self.accum.finalize_step(bucket_id, snap.weights, cal)
        frame_seqs = tuple(sorted({f.frame_seq for f in frames}))

        admission = self.gate.evaluate_admission(
            shard=merged_shard,
            step_result=step_result,
            calibration=cal,
            ledger_snapshot=snap,
            frame_seqs=frame_seqs,
            retracted_seqs=retracted_seqs,
        )
        if not admission.admitted:
            self.store.record_quarantine(
                QuarantineRecord(
                    frame_seq=frame_seqs[0] if frame_seqs else -1,
                    version_id=cal.version_id,
                    reason=",".join(admission.quarantined_reasons),
                    detail={"idempotency_key": idempotency_key},
                )
            )
            return IngestExecutionReport(
                idempotency_key=idempotency_key,
                deduplicated=False,
                admitted=False,
                calibration_rev=cal.version_id,
                lock_rev=snap.lock_rev,
                total_frames=feed_report.total_count,
                active_frames=feed_report.active_count,
                masked_frames=feed_report.masked_count,
                future_fenced_frames=feed_report.future_fenced_count,
                damped_stations=admission.damped_stations,
                updated_weights=snap.weights,
            )

        payload_digest = build_payload_digest(
            {
                "idempotency_key": idempotency_key,
                "version_id": cal.version_id,
                "config_digest": cal.config_digest,
                "canonical_digest": merged_shard.canonical_digest,
                "frame_seqs": list(frame_seqs),
            }
        )
        commit = self.store.commit_batch(
            BatchCommitRecord(
                idempotency_key=idempotency_key,
                version_id=cal.version_id,
                config_digest=cal.config_digest,
                frame_seqs=frame_seqs,
                sample_count=feed_report.active_count,
                weight_delta=step_result.weight_delta,
                payload_digest=payload_digest,
            ),
            expected_lock_rev=lock_rev,
        )
        return IngestExecutionReport(
            idempotency_key=idempotency_key,
            deduplicated=commit.deduplicated,
            admitted=True,
            calibration_rev=commit.active_version,
            lock_rev=commit.lock_rev,
            total_frames=feed_report.total_count,
            active_frames=feed_report.active_count,
            masked_frames=feed_report.masked_count,
            future_fenced_frames=feed_report.future_fenced_count,
            damped_stations=admission.damped_stations,
            updated_weights=commit.weights,
        )

    # ------------------------------------------------------------------
    # Same-round continuation (同轮续算): split/out-of-order uploads of one
    # test round accumulate into a persisted session and publish weights
    # identical to the single full-batch computation.
    # ------------------------------------------------------------------

    def _round_shard(self, state: RoundSessionState) -> ShardAccumulator:
        return ShardAccumulator(
            shard_id=f"round:{state.round_id}",
            calibration_rev=state.version_id,
            config_digest=state.config_digest,
            active_count=state.active_count,
            masked_count=state.masked_count,
            sum_bias=state.sum_bias,
            sum_clearance_z=state.sum_clearance_z,
            sum_amp_z=state.sum_amp_z,
            sum_harmonic_z=state.sum_harmonic_z,
            sum_label=state.sum_label,
            sum_rpm=state.sum_rpm,
            grad_bias=state.grad_bias,
            grad_clearance=state.grad_clearance,
            grad_amp=state.grad_amp,
            grad_harmonic=state.grad_harmonic,
            station_counts=dict(state.station_counts),
            canonical_digest="",
        )

    def _round_bucket(self, state: RoundSessionState) -> RotorGradientBucket:
        return RotorGradientBucket(
            bucket_id=f"round-{state.round_id}",
            calibration_rev=state.version_id,
            config_digest=state.config_digest,
            active_count=state.active_count,
            masked_count=state.masked_count,
            grad_sum_bias=state.grad_bias,
            grad_sum_clearance=state.grad_clearance,
            grad_sum_amp=state.grad_amp,
            grad_sum_harmonic=state.grad_harmonic,
            rpm_sum=state.sum_rpm,
            micro_batches_folded=state.chunks_committed,
        )

    def _evaluate_publishable(
        self,
        state: RoundSessionState,
        snap: LedgerSnapshot,
        received: dict[str, int],
        step_updated_weights: tuple[float, float, float, float],
    ) -> tuple[bool, tuple[str, ...]]:
        if state.status == "published":
            return False, ()
        reasons: list[str] = []
        if state.status != "open":
            reasons.append("round_not_open")
        if state.version_id != snap.active_version or state.config_digest != snap.active_digest:
            reasons.append("stale_calibration")
        if state.open_lock_rev != snap.lock_rev:
            reasons.append("ledger_advanced")
        missing = [s for s in state.expected_stations if s not in received]
        if missing:
            reasons.append("stations_missing:" + ",".join(missing))
        bad_frames = [s for s in self.store.round_frame_seqs(state.round_id) if self.store.is_frame_retracted(s)]
        if bad_frames:
            reasons.append("retracted_frames:" + ",".join(str(s) for s in bad_frames))
        if any(not math.isfinite(v) for v in step_updated_weights):
            reasons.append("non_finite_weight")
        return (not reasons), tuple(reasons)

    def open_round(self, round_id: str, expected_stations: Sequence[str] = ()) -> RoundStatusReport:
        """Open (idempotently re-open) a round bound to the active calibration and current weights."""
        cal = self.store.get_active_calibration()
        snap = self.store.get_ledger_snapshot()
        self.store.open_round_session(
            round_id=round_id,
            version_id=cal.version_id,
            config_digest=cal.config_digest,
            base_weights=snap.weights,
            open_lock_rev=snap.lock_rev,
            expected_stations=expected_stations,
        )
        return self.round_status(round_id)

    def abort_round(self, round_id: str) -> RoundStatusReport:
        self.store.abort_round_session(round_id)
        return self.round_status(round_id)

    def ingest_round_chunk(
        self,
        round_id: str,
        frames: Sequence[StationFrame],
        chunk_key: str,
        window_cutoff_ms: int,
        batch_size: int = 8,
        max_attempts: int = 6,
    ) -> RoundChunkReport:
        """Fold one uploaded chunk into the round session with sample-level idempotency.

        Re-sent chunks (same chunk_key) deduplicate; re-split retries carrying already
        received samples are filtered by the persisted sample registry, so concurrent
        retries and crash recovery neither re-record nor miss samples.
        """
        digests: dict[str, str] = {}
        unique_frames: list[StationFrame] = []
        intra_dups = 0
        for frame in frames:
            digest = sample_payload_digest(frame)
            prior = digests.get(frame.sample_id)
            if prior is not None:
                if prior != digest:
                    raise IdempotencyConflictError(
                        f"sample {frame.sample_id} appears twice in chunk {chunk_key} with different payload"
                    )
                intra_dups += 1
                continue
            digests[frame.sample_id] = digest
            unique_frames.append(frame)

        outcome = None
        for _ in range(max(1, max_attempts)):
            state = self.store.get_round_session(round_id)
            cal = self.store.get_calibration_version(state.version_id)
            new_ids, _dup_ids = self.store.classify_round_samples(round_id, digests)
            if new_ids:
                fresh_frames = [f for f in unique_frames if f.sample_id in new_ids]
                retracted_seqs = {
                    f.frame_seq for f in fresh_frames if self.store.is_frame_retracted(f.frame_seq)
                }
                feed_report = self.feed.ingest_frames(
                    fresh_frames, cal, window_cutoff_ms=window_cutoff_ms, retracted_seqs=retracted_seqs
                )
                micro_batches = self.feed.split_micro_batches(feed_report.frames, max(1, batch_size))
                shards = []
                for idx, mb in enumerate(micro_batches):
                    masked = self.masker.scale_and_mask_batch(mb, cal)
                    shards.append(
                        self.reducer.reduce_shard(
                            masked.features,
                            state.base_weights,
                            shard_id=f"round-{round_id}-{chunk_key}-{idx}",
                            calibration_rev=cal.version_id,
                            config_digest=cal.config_digest,
                        )
                    )
                merged = (
                    self.reducer.merge_shards(shards, target_shard_id=f"round-{round_id}-{chunk_key}")
                    if shards
                    else self.reducer.reduce_shard(
                        (),
                        state.base_weights,
                        shard_id=f"round-{round_id}-{chunk_key}",
                        calibration_rev=cal.version_id,
                        config_digest=cal.config_digest,
                    )
                )
                active_by_id = {f.sample_id: f.active_mask for f in feed_report.frames}
                new_records = tuple(
                    RoundSampleRecord(
                        sample_id=f.sample_id,
                        sample_digest=digests[f.sample_id],
                        frame_seq=f.frame_seq,
                        station_id=f.station_id,
                        active=active_by_id[f.sample_id],
                    )
                    for f in fresh_frames
                )
                delta = RoundAccumDelta(
                    active_count=merged.active_count,
                    masked_count=merged.masked_count,
                    sum_bias=merged.sum_bias,
                    sum_clearance_z=merged.sum_clearance_z,
                    sum_amp_z=merged.sum_amp_z,
                    sum_harmonic_z=merged.sum_harmonic_z,
                    sum_label=merged.sum_label,
                    sum_rpm=merged.sum_rpm,
                    grad_bias=merged.grad_bias,
                    grad_clearance=merged.grad_clearance,
                    grad_amp=merged.grad_amp,
                    grad_harmonic=merged.grad_harmonic,
                    station_counts=dict(merged.station_counts),
                )
            else:
                new_records = ()
                delta = RoundAccumDelta(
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
                )
            payload_digest = build_payload_digest(
                {"round_id": round_id, "chunk_key": chunk_key, "samples": sorted(digests.items())}
            )
            try:
                outcome = self.store.commit_round_chunk(
                    round_id=round_id,
                    chunk_key=chunk_key,
                    payload_digest=payload_digest,
                    sample_digests=digests,
                    new_samples=new_records,
                    delta=delta,
                )
                break
            except RoundConcurrencyConflictError:
                continue
        if outcome is None:
            raise RoundConcurrencyConflictError(
                f"round {round_id} chunk {chunk_key} failed to commit after {max_attempts} attempts"
            )

        status = self.round_status(round_id)
        return RoundChunkReport(
            round_id=round_id,
            chunk_key=chunk_key,
            deduplicated=outcome.deduplicated,
            accepted_samples=outcome.accepted_count,
            duplicate_samples=outcome.duplicate_count,
            intra_chunk_duplicates=intra_dups,
            active_count=outcome.active_count,
            masked_count=outcome.masked_count,
            chunks_committed=outcome.chunks_committed,
            provisional_weights=status.provisional_weights,
            flutter_verdict=str(status.flutter["verdict"]),
            provisional=bool(status.flutter["provisional"]),
        )

    def round_status(self, round_id: str) -> RoundStatusReport:
        """Mid-run view: provisional weights, station coverage, flutter adjudication, publishability."""
        state = self.store.get_round_session(round_id)
        cal = self.store.get_calibration_version(state.version_id)
        snap = self.store.get_ledger_snapshot()
        received = self.store.round_station_received(round_id)
        shard = self._round_shard(state)
        step = self.accum.compute_step(self._round_bucket(state), state.base_weights, cal)
        risk = self.gate.assess_round_risk(
            shard, cal, tuple(sorted(received)), state.expected_stations
        )
        publishable, reasons = self._evaluate_publishable(state, snap, received, step.updated_weights)
        return RoundStatusReport(
            round_id=state.round_id,
            status=state.status,
            calibration_rev=state.version_id,
            config_digest=state.config_digest,
            base_weights=state.base_weights,
            open_lock_rev=state.open_lock_rev,
            current_lock_rev=snap.lock_rev,
            expected_stations=state.expected_stations,
            received_stations=tuple(sorted(received)),
            missing_stations=risk.missing_stations,
            active_count=state.active_count,
            masked_count=state.masked_count,
            chunks_committed=state.chunks_committed,
            provisional_weights=step.updated_weights,
            weight_delta_preview=step.weight_delta,
            flutter=risk.to_dict(),
            publishable=publishable,
            publish_block_reasons=reasons,
            published_weights=state.published_weights,
            publish_lock_rev=state.publish_lock_rev,
        )

    def publish_round(self, round_id: str) -> RoundPublishReport:
        """System-adjudicated publish: official weights and ledger commit take effect atomically."""
        state = self.store.get_round_session(round_id)
        if state.status == "published":
            outcome = self.store.publish_round_session(
                round_id=round_id,
                weight_delta=state.publish_delta or (0.0, 0.0, 0.0, 0.0),
                sample_count=state.active_count,
                frame_seqs=(),
                payload_digest="",
            )
            return RoundPublishReport(
                round_id=round_id,
                deduplicated=True,
                lock_rev=outcome.lock_rev,
                active_version=outcome.active_version,
                weights=outcome.weights,
                weight_delta=outcome.weight_delta,
                total_samples=outcome.total_samples,
                sample_count=outcome.sample_count,
            )

        cal = self.store.get_calibration_version(state.version_id)
        shard = self._round_shard(state)
        step = self.accum.compute_step(self._round_bucket(state), state.base_weights, cal)
        frame_seqs = self.store.round_frame_seqs(round_id)
        retracted = {s for s in frame_seqs if self.store.is_frame_retracted(s)}
        admission = self.gate.evaluate_admission(
            shard=shard,
            step_result=step,
            calibration=cal,
            ledger_snapshot=self.store.get_ledger_snapshot(),
            frame_seqs=frame_seqs,
            retracted_seqs=retracted,
        )
        if not admission.admitted:
            self.store.record_quarantine(
                QuarantineRecord(
                    frame_seq=frame_seqs[0] if frame_seqs else -1,
                    version_id=cal.version_id,
                    reason=",".join(admission.quarantined_reasons),
                    detail={"round_id": round_id},
                )
            )
            raise RoundPublishError(
                f"round {round_id} quarantined: {','.join(admission.quarantined_reasons)}",
                admission.quarantined_reasons,
            )

        payload_digest = build_payload_digest(
            {
                "round_id": round_id,
                "version_id": cal.version_id,
                "config_digest": cal.config_digest,
                "frame_seqs": list(frame_seqs),
                "active_count": state.active_count,
                "sum_c": str(state.sum_clearance_z),
                "sum_a": str(state.sum_amp_z),
                "sum_h": str(state.sum_harmonic_z),
                "grad": [
                    str(state.grad_bias),
                    str(state.grad_clearance),
                    str(state.grad_amp),
                    str(state.grad_harmonic),
                ],
            }
        )
        outcome = self.store.publish_round_session(
            round_id=round_id,
            weight_delta=step.weight_delta,
            sample_count=step.active_count,
            frame_seqs=frame_seqs,
            payload_digest=payload_digest,
        )
        self.gate.sync_ledger_version(self.store.get_ledger_snapshot())
        return RoundPublishReport(
            round_id=round_id,
            deduplicated=outcome.deduplicated,
            lock_rev=outcome.lock_rev,
            active_version=outcome.active_version,
            weights=outcome.weights,
            weight_delta=outcome.weight_delta,
            total_samples=outcome.total_samples,
            sample_count=outcome.sample_count,
        )


    def run_demo(self) -> dict[str, Any]:
        frames_a = self.replay.generate_synthetic_frames(
            24, seed=101, base_ts_ms=1000, include_faults=True, start_frame_seq=100
        )
        res_a = self.ingest_and_update(frames_a, idempotency_key="demo-batch-a", window_cutoff_ms=5000, batch_size=6)

        cal_v2 = CalibrationVersion(
            version_id="cal-v2.0",
            nominal_clearance_um=1430.0,
            clearance_scale_um=110.0,
            base_lr=0.04,
            burst_z_threshold=3.0,
        )
        rev_v2 = self.activate_calibration(cal_v2, expected_lock_rev=res_a.lock_rev)
        frames_b = self.replay.generate_synthetic_frames(
            16, seed=202, base_ts_ms=6000, include_faults=False, start_frame_seq=200
        )
        res_b = self.ingest_and_update(frames_b, idempotency_key="demo-batch-b", window_cutoff_ms=9000, batch_size=4)
        frames_c = self.replay.generate_synthetic_frames(
            16, seed=303, base_ts_ms=7000, include_faults=False, start_frame_seq=201
        )
        res_c = self.ingest_and_update(frames_c, idempotency_key="demo-batch-c", window_cutoff_ms=9000, batch_size=4)

        retract_res = self.retract_late_frame(frame_seq=200, reason="late_probe_drift", expected_lock_rev=res_c.lock_rev)
        rollback_res = self.rollback_calibration("cal-v1.0", expected_lock_rev=retract_res.lock_rev)
        final_snap = self.snapshot()

        return {
            "status": "ok",
            "batch_a": res_a.to_dict(),
            "upgraded_lock_rev": rev_v2,
            "batch_b": res_b.to_dict(),
            "batch_c": res_c.to_dict(),
            "retracted_frame_seq": retract_res.frame_seq,
            "rollback": {
                "previous_version": rollback_res.previous_version,
                "active_version": rollback_res.active_version,
                "isolated_commits": rollback_res.isolated_commits,
                "lock_rev": rollback_res.lock_rev,
            },
            "final_snapshot": final_snap.to_dict(),
        }

    def run_bench(self, items: int = 800, batch_size: int = 32) -> LinearBenchReport:
        cal = self.store.get_active_calibration()
        return self.replay.run_linear_bench(items=items, batch_size=batch_size, calibration=cal)

    def run_round_bench(
        self, items: int = 800, chunk_size: int = 64, batch_size: int = 32
    ) -> dict[str, Any]:
        """Round-path throughput/memory probe over the persisted continuation pipeline."""
        cal = self.store.get_active_calibration()
        frames = self.replay.generate_synthetic_frames(items, seed=9613, include_faults=True)
        cutoff = 10_000_000
        round_id = f"bench-round-{items}-{chunk_size}-{time.time_ns()}"
        chunk_size = max(1, chunk_size)

        tracemalloc.start()
        t0 = time.perf_counter()
        self.open_round(round_id, expected_stations=())
        chunks = [frames[i : i + chunk_size] for i in range(0, len(frames), chunk_size)]
        for idx, chunk in enumerate(chunks):
            self.ingest_round_chunk(
                round_id, chunk, chunk_key=f"bk-{idx}", window_cutoff_ms=cutoff, batch_size=batch_size
            )
        publish = self.publish_round(round_id)
        total_ms = (time.perf_counter() - t0) * 1000.0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        throughput = (items / (total_ms / 1000.0)) if total_ms > 0.0 else 0.0
        return {
            "items": items,
            "chunk_size": chunk_size,
            "chunks": len(chunks),
            "elapsed_ms": total_ms,
            "throughput_items_per_sec": throughput,
            "peak_memory_kb": peak_bytes / 1024.0,
            "final_weights": list(publish.weights),
        }

    def run_round_replay(self, items: int = 48, seed: int = 9613) -> dict[str, Any]:
        """Fault-injection replay for same-round continuation.

        Scenario: one test round is uploaded in irregular shuffled chunks; the process
        "crashes" mid-round (coordinator closed, ledger file kept); a resumed coordinator
        re-opens the round, retries an already-committed chunk, re-splits the remainder
        with different keys, publishes, and the official weights are compared against
        the single full-batch reference computed by the classic one-shot path.
        """
        base_cal = CalibrationVersion(version_id="cal-v1.0")
        frames = self.replay.generate_synthetic_frames(
            items, seed=seed, base_ts_ms=20_000, include_faults=True, start_frame_seq=900
        )
        cutoff = 20_000 + items * 5 + 10_000
        stations = tuple(sorted({f.station_id for f in frames}))

        ref = TestcellCoordinator(":memory:", default_calibration=base_cal)
        try:
            ref.ingest_and_update(
                frames, idempotency_key="ref-full", window_cutoff_ms=cutoff, batch_size=len(frames)
            )
            ref_snap = ref.snapshot()
            ref_weights = ref_snap.weights
            ref_samples = ref_snap.total_samples
        finally:
            ref.close()

        shuffled = list(frames)
        random.Random(seed + 1).shuffle(shuffled)
        first_leg = [shuffled[:7], shuffled[7:19]]
        rest = shuffled[19:]

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "round-ledger.sqlite3"
            leg_a = TestcellCoordinator(db_path, default_calibration=base_cal)
            leg_a.open_round("round-1", expected_stations=stations)
            leg_a.ingest_round_chunk("round-1", first_leg[0], chunk_key="ck-0", window_cutoff_ms=cutoff, batch_size=4)
            early_status = leg_a.round_status("round-1")
            leg_a.ingest_round_chunk("round-1", first_leg[1], chunk_key="ck-1", window_cutoff_ms=cutoff, batch_size=4)
            leg_a.close()  # simulated interruption: no publish, process gone

            leg_b = TestcellCoordinator(db_path, default_calibration=base_cal)
            try:
                reopened = leg_b.open_round("round-1", expected_stations=stations)
                retry_same = leg_b.ingest_round_chunk(
                    "round-1", first_leg[1], chunk_key="ck-1", window_cutoff_ms=cutoff, batch_size=4
                )
                # Re-split retry under a NEW key: committed samples mixed with fresh ones.
                overlap = first_leg[1][:4] + rest[:6]
                overlap_report = leg_b.ingest_round_chunk(
                    "round-1", overlap, chunk_key="rk-mix", window_cutoff_ms=cutoff, batch_size=3
                )
                remainder = rest[6:]
                re_chunks = [remainder[i::3] for i in range(3)]
                re_reports = [
                    leg_b.ingest_round_chunk(
                        "round-1", chunk, chunk_key=f"rk-{idx}", window_cutoff_ms=cutoff, batch_size=3
                    )
                    for idx, chunk in enumerate(re_chunks)
                ]
                retry_resplit = leg_b.ingest_round_chunk(
                    "round-1", re_chunks[1], chunk_key="rk-1", window_cutoff_ms=cutoff, batch_size=3
                )
                pre_publish = leg_b.round_status("round-1")
                published = leg_b.publish_round("round-1")
                republish = leg_b.publish_round("round-1")
                final_snap = leg_b.snapshot()
            finally:
                leg_b.close()

        parity_diff = max(abs(a - b) for a, b in zip(published.weights, ref_weights))
        duplicates_blocked = (
            retry_same.duplicate_samples + overlap_report.duplicate_samples + retry_resplit.duplicate_samples
        )
        ok = (
            parity_diff == 0.0
            and final_snap.total_samples == ref_samples
            and published.sample_count == ref_samples
            and retry_same.deduplicated
            and retry_resplit.deduplicated
            and republish.deduplicated
            and overlap_report.accepted_samples == 6
            and overlap_report.duplicate_samples == 4
            and not early_status.publishable
            and early_status.missing_stations
            and early_status.provisional_weights != published.weights
            and pre_publish.publishable
        )
        return {
            "status": "ok" if ok else "failed",
            "reference": {"weights": list(ref_weights), "total_samples": ref_samples},
            "mid_round": {
                "provisional_weights": list(early_status.provisional_weights),
                "publishable": early_status.publishable,
                "missing_stations": list(early_status.missing_stations),
                "flutter": early_status.flutter,
            },
            "resumed": {
                "reopened_status": reopened.status,
                "retry_same_chunk_deduplicated": retry_same.deduplicated,
                "overlap_chunk": {
                    "accepted_samples": overlap_report.accepted_samples,
                    "duplicate_samples": overlap_report.duplicate_samples,
                },
                "resplit_chunks": [r.chunks_committed for r in re_reports],
                "retry_resplit_deduplicated": retry_resplit.deduplicated,
                "duplicates_blocked": duplicates_blocked,
            },
            "published": published.to_dict(),
            "republish_deduplicated": republish.deduplicated,
            "final_snapshot": final_snap.to_dict(),
            "parity": {
                "max_abs_diff_vs_full_batch": parity_diff,
                "exact_match": parity_diff == 0.0,
                "sample_count_match": final_snap.total_samples == ref_samples,
            },
        }


    def run_fault_replay(self) -> dict[str, Any]:
        cal = self.store.get_active_calibration()
        frames = self.replay.generate_synthetic_frames(48, seed=9613, base_ts_ms=10_000, include_faults=True)
        parity = self.replay.verify_order_and_split_parity(frames, cal, window_cutoff_ms=50_000)

        offset_vals = [100_000.0 + i * 0.002 for i in range(12)]
        offset_masks = [True] * 10 + [False, False]
        norm_vals, moment = self.masker.normalize_offset_batch(offset_vals, offset_masks, cal.variance_floor)
        offset_finite = all(math.isfinite(v) for v in norm_vals) and norm_vals[-1] == 0.0 and norm_vals[-2] == 0.0

        surge_report = self.gate.compute_harmonic_risk_weights(
            station_ids=("ST-01", "ST-02", "ST-03"),
            harmonic_logits=(500.0, 498.0, -500.0),
            active_masks=(True, True, True),
        )
        surge_ok = (
            not surge_report.all_masked
            and math.isfinite(surge_report.log_partition)
            and abs(sum(surge_report.probabilities) - 1.0) < 1e-9
        )

        return {
            "status": "ok" if (parity.all_passed and offset_finite and surge_ok) else "failed",
            "parity": parity.to_dict(),
            "offset_moment": {
                "mean": moment.mean,
                "variance": moment.variance,
                "offset_finite": offset_finite,
            },
            "surge_gate": {
                "log_partition": surge_report.log_partition,
                "probabilities": list(surge_report.probabilities),
                "surge_ok": surge_ok,
            },
        }


def load_default_calibration(config_path: str | Path | None = None) -> CalibrationVersion:
    if config_path is None:
        candidate = Path(__file__).resolve().parents[2] / "config" / "defaults.json"
    else:
        candidate = Path(config_path)
    if not candidate.is_file():
        return CalibrationVersion(version_id="cal-v1.0")
    data = json.loads(candidate.read_text(encoding="utf-8"))
    cal_dict = data.get("default_calibration") or {}
    return CalibrationVersion(**cal_dict)
