from __future__ import annotations

import random
import time
import tracemalloc
from typing import Sequence

from turbofan_tip_vib.blade_gap_masker.service import BladeGapMaskerService
from turbofan_tip_vib.flutter_shard_sum.service import FlutterShardSumService
from turbofan_tip_vib.hangar_wal_store.contracts import CalibrationVersion
from turbofan_tip_vib.rotor_grad_accum.contracts import OptimizerStepResult
from turbofan_tip_vib.rotor_grad_accum.service import RotorGradAccumService
from turbofan_tip_vib.testcell_vib_feed.contracts import StationFrame
from turbofan_tip_vib.testcell_vib_feed.service import TestcellVibFeedService
from turbofan_tip_vib.tip_order_replay.contracts import LinearBenchReport, ParityCheckReport


class TipOrderReplayService:
    """Verifies order/split/mask invariance and measures linear-time memory & latency."""

    def __init__(self) -> None:
        self._feed = TestcellVibFeedService()
        self._masker = BladeGapMaskerService()
        self._reducer = FlutterShardSumService()
        self._accum = RotorGradAccumService()

    def generate_synthetic_frames(
        self,
        count: int,
        seed: int = 9613,
        base_ts_ms: int = 100_000,
        include_faults: bool = True,
        start_frame_seq: int = 100,
    ) -> tuple[StationFrame, ...]:
        rng = random.Random(seed)
        stations = ("ST-01", "ST-02", "ST-03", "ST-04", "ST-05", "ST-06", "ST-07", "ST-08")
        frames: list[StationFrame] = []
        for idx in range(count):
            station_id = stations[idx % len(stations)]
            blade_index = (idx // len(stations)) % 24
            frame_seq = start_frame_seq + (idx // 16)
            rpm = 7800.0 + (idx % 12) * 320.0
            clearance = 1440.0 + rng.uniform(-35.0, 35.0)
            vib_amp = 38.0 + rng.uniform(-8.0, 14.0)
            harmonic_db = 66.0 + rng.uniform(-5.0, 9.0)
            label = min(1.0, max(0.0, 0.25 + 0.01 * (vib_amp - 38.0) + 0.015 * (harmonic_db - 66.0)))
            probe_online = True
            is_padding = False
            if include_faults and idx % 19 == 17:
                probe_online = False
            if include_faults and idx % 23 == 21:
                is_padding = True
            frames.append(
                StationFrame(
                    sample_id=f"S-{idx:05d}",
                    frame_seq=frame_seq,
                    station_id=station_id,
                    blade_index=blade_index,
                    rpm=rpm,
                    capture_ts_ms=base_ts_ms + idx * 5,
                    tip_clearance_um=clearance,
                    vib_amp_um=vib_amp,
                    harmonic_db=harmonic_db,
                    flutter_label=label,
                    probe_online=probe_online,
                    is_padding=is_padding,
                )
            )
        return tuple(frames)

    def _run_pipeline_with_batch_size(
        self,
        frames: Sequence[StationFrame],
        calibration: CalibrationVersion,
        initial_weights: tuple[float, float, float, float],
        window_cutoff_ms: int,
        batch_size: int,
        bucket_id: str,
    ) -> OptimizerStepResult:
        feed_report = self._feed.ingest_frames(frames, calibration, window_cutoff_ms)
        micro_batches = self._feed.split_micro_batches(feed_report.frames, batch_size)
        self._accum.open_bucket(bucket_id, calibration)
        for mb_idx, mb in enumerate(micro_batches):
            masked = self._masker.scale_and_mask_batch(mb, calibration)
            shard = self._reducer.reduce_shard(
                masked.features,
                initial_weights,
                shard_id=f"{bucket_id}-mb-{mb_idx}",
                calibration_rev=calibration.version_id,
                config_digest=calibration.config_digest,
            )
            self._accum.fold_shard(bucket_id, shard, calibration)
        return self._accum.finalize_step(bucket_id, initial_weights, calibration)

    def _run_sharded_pipeline(
        self,
        frames: Sequence[StationFrame],
        calibration: CalibrationVersion,
        initial_weights: tuple[float, float, float, float],
        window_cutoff_ms: int,
        num_shards: int = 3,
    ) -> OptimizerStepResult:
        feed_report = self._feed.ingest_frames(frames, calibration, window_cutoff_ms)
        partitions: list[list] = [[] for _ in range(num_shards)]
        for idx, frame in enumerate(feed_report.frames):
            partitions[idx % num_shards].append(frame)

        shards = []
        for s_idx, part in enumerate(partitions):
            masked = self._masker.scale_and_mask_batch(part, calibration)
            shards.append(
                self._reducer.reduce_shard(
                    masked.features,
                    initial_weights,
                    shard_id=f"station-part-{s_idx}",
                    calibration_rev=calibration.version_id,
                    config_digest=calibration.config_digest,
                )
            )
        merged = self._reducer.merge_shards(shards, target_shard_id="sharded-merged")
        self._accum.open_bucket("sharded-run", calibration)
        self._accum.fold_shard("sharded-run", merged, calibration)
        return self._accum.finalize_step("sharded-run", initial_weights, calibration)

    def _max_weight_diff(
        self, a: tuple[float, float, float, float], b: tuple[float, float, float, float]
    ) -> float:
        return max(abs(x - y) for x, y in zip(a, b))

    def verify_order_and_split_parity(
        self,
        frames: Sequence[StationFrame],
        calibration: CalibrationVersion,
        initial_weights: tuple[float, float, float, float] = (0.1, -0.05, 0.2, 0.15),
        window_cutoff_ms: int = 10_000_000,
        seed: int = 42,
        tolerance: float = 1e-11,
    ) -> ParityCheckReport:
        if not frames:
            raise ValueError("frames must be non-empty for parity check")

        full_res = self._run_pipeline_with_batch_size(
            frames, calibration, initial_weights, window_cutoff_ms, len(frames), "full"
        )
        single_res = self._run_pipeline_with_batch_size(
            frames, calibration, initial_weights, window_cutoff_ms, 1, "single"
        )
        micro_res = self._run_pipeline_with_batch_size(
            frames, calibration, initial_weights, window_cutoff_ms, 3, "micro3"
        )

        shuffled = list(frames)
        random.Random(seed).shuffle(shuffled)
        shuffle_res = self._run_pipeline_with_batch_size(
            shuffled, calibration, initial_weights, window_cutoff_ms, 5, "shuffle5"
        )
        sharded_res = self._run_sharded_pipeline(
            shuffled, calibration, initial_weights, window_cutoff_ms, num_shards=3
        )

        padded = list(frames) + [
            StationFrame(
                sample_id=f"PAD-{i}",
                frame_seq=9999,
                station_id="ST-99",
                blade_index=i,
                rpm=8500.0,
                capture_ts_ms=window_cutoff_ms - 10,
                tip_clearance_um=-9999.0,
                vib_amp_um=5000.0,
                harmonic_db=190.0,
                flutter_label=1.0,
                probe_online=(i % 2 == 0),
                is_padding=True,
            )
            for i in range(6)
        ]
        padded_res = self._run_pipeline_with_batch_size(
            padded, calibration, initial_weights, window_cutoff_ms, 4, "padded4"
        )

        d_single = self._max_weight_diff(single_res.updated_weights, full_res.updated_weights)
        d_micro = self._max_weight_diff(micro_res.updated_weights, full_res.updated_weights)
        d_shuffle = self._max_weight_diff(shuffle_res.updated_weights, full_res.updated_weights)
        d_sharded = self._max_weight_diff(sharded_res.updated_weights, full_res.updated_weights)
        d_padded = self._max_weight_diff(padded_res.updated_weights, full_res.updated_weights)

        all_passed = all(
            d <= tolerance for d in (d_single, d_micro, d_shuffle, d_sharded, d_padded)
        )
        return ParityCheckReport(
            sample_count=len(frames),
            active_count=full_res.active_count,
            single_vs_full_max_diff=d_single,
            micro_vs_full_max_diff=d_micro,
            shuffle_vs_full_max_diff=d_shuffle,
            sharded_vs_full_max_diff=d_sharded,
            padded_vs_clean_max_diff=d_padded,
            all_passed=all_passed,
            reference_weights=full_res.updated_weights,
            details={"tolerance": tolerance, "shuffle_seed": seed},
        )

    def run_linear_bench(
        self,
        items: int = 800,
        batch_size: int = 32,
        calibration: CalibrationVersion | None = None,
    ) -> LinearBenchReport:
        cal = calibration or CalibrationVersion(version_id="cal-bench-v1")
        frames = self.generate_synthetic_frames(items, seed=9613, include_faults=True)
        cutoff = 10_000_000
        weights = (0.0, 0.0, 0.0, 0.0)
        batch_latencies_ms: list[float] = []

        tracemalloc.start()
        t0 = time.perf_counter()
        self._accum.open_bucket("bench-epoch", cal)
        feed_report = self._feed.ingest_frames(frames, cal, cutoff)
        micro_batches = self._feed.split_micro_batches(feed_report.frames, batch_size)
        for idx, mb in enumerate(micro_batches):
            b0 = time.perf_counter()
            masked = self._masker.scale_and_mask_batch(mb, cal)
            shard = self._reducer.reduce_shard(
                masked.features,
                weights,
                shard_id=f"bench-{idx}",
                calibration_rev=cal.version_id,
                config_digest=cal.config_digest,
            )
            self._accum.fold_shard("bench-epoch", shard, cal)
            batch_latencies_ms.append((time.perf_counter() - b0) * 1000.0)

        step = self._accum.finalize_step("bench-epoch", weights, cal)
        total_ms = (time.perf_counter() - t0) * 1000.0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        sorted_lat = sorted(batch_latencies_ms) if batch_latencies_ms else [0.0]
        p95_idx = min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat)))
        throughput = (items / (total_ms / 1000.0)) if total_ms > 0.0 else 0.0

        return LinearBenchReport(
            items=items,
            batch_size=batch_size,
            batches=len(micro_batches),
            elapsed_ms=total_ms,
            throughput_items_per_sec=throughput,
            p95_batch_ms=sorted_lat[p95_idx],
            peak_memory_kb=peak_bytes / 1024.0,
            final_weights=step.updated_weights,
        )
