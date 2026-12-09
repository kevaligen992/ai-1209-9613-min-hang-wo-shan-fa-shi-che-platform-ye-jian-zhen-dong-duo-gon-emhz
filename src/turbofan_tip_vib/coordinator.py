from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from turbofan_tip_vib.blade_gap_masker import BladeGapMaskerService
from turbofan_tip_vib.flutter_shard_sum import FlutterShardSumService, build_payload_digest
from turbofan_tip_vib.hangar_wal_store import (
    BatchCommitRecord,
    CalibrationVersion,
    HangarWalStore,
    LedgerSnapshot,
    QuarantineRecord,
    RetractionOutcome,
    RollbackOutcome,
)
from turbofan_tip_vib.harmonic_outlier_gate import HarmonicOutlierGateService
from turbofan_tip_vib.rotor_grad_accum import RotorGradAccumService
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
