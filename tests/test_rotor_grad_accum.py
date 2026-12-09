from __future__ import annotations

import math
import unittest

from turbofan_tip_vib.blade_gap_masker import BladeGapMaskerService
from turbofan_tip_vib.flutter_shard_sum import FlutterShardSumService
from turbofan_tip_vib.hangar_wal_store import CalibrationVersion
from turbofan_tip_vib.rotor_grad_accum import (
    GradientAccumError,
    RotorGradAccumService,
    StaleAccumulatorError,
)
from turbofan_tip_vib.testcell_vib_feed import StationFrame, TestcellVibFeedService


class TestRotorGradAccum(unittest.TestCase):
    def setUp(self) -> None:
        self.feed = TestcellVibFeedService()
        self.masker = BladeGapMaskerService()
        self.reducer = FlutterShardSumService()
        self.accum = RotorGradAccumService()
        self.cal = CalibrationVersion(version_id="cal-v1.0", grad_clip_norm=0.8)

    def _build_shard(self, frames: list[StationFrame], cal: CalibrationVersion, weights=(0.0, 0.0, 0.0, 0.0)):
        rep = self.feed.ingest_frames(frames, cal, window_cutoff_ms=10_000)
        masked = self.masker.scale_and_mask_batch(rep.frames, cal)
        return self.reducer.reduce_shard(
            masked.features,
            weights,
            shard_id="sh-1",
            calibration_rev=cal.version_id,
            config_digest=cal.config_digest,
        )

    def test_micro_batch_accumulation_equals_single_batch_step(self) -> None:
        frames = [
            StationFrame(f"s{i}", 10 + i, f"ST-0{(i % 4) + 1}", i, 8200.0 + i * 50, 500, 1420.0 + i * 3, 45.0 + i, 70.0 + i, 0.35)
            for i in range(6)
        ]
        w0 = (0.05, -0.02, 0.1, 0.04)

        full_shard = self._build_shard(frames, self.cal, w0)
        self.accum.open_bucket("full", self.cal)
        self.accum.fold_shard("full", full_shard, self.cal)
        full_step = self.accum.finalize_step("full", w0, self.cal)

        self.accum.open_bucket("micro", self.cal)
        for idx in range(0, len(frames), 2):
            sub_shard = self._build_shard(frames[idx : idx + 2], self.cal, w0)
            self.accum.fold_shard("micro", sub_shard, self.cal)
        micro_step = self.accum.finalize_step("micro", w0, self.cal)

        for a, b in zip(full_step.updated_weights, micro_step.updated_weights):
            self.assertAlmostEqual(a, b, places=13)

    def test_gradient_norm_clipping_caps_extreme_bursts(self) -> None:
        frames = [
            StationFrame("b1", 1, "ST-01", 0, 12500.0, 500, 900.0, 180.0, 125.0, 0.0),
            StationFrame("b2", 1, "ST-02", 1, 12500.0, 500, 910.0, 185.0, 128.0, 0.0),
        ]
        shard = self._build_shard(frames, self.cal, (0.5, -0.5, 0.8, 0.8))
        self.accum.open_bucket("clip", self.cal)
        self.accum.fold_shard("clip", shard, self.cal)
        step = self.accum.finalize_step("clip", (0.5, -0.5, 0.8, 0.8), self.cal)
        self.assertTrue(step.was_clipped)
        self.assertGreater(step.raw_grad_norm, self.cal.grad_clip_norm)
        self.assertAlmostEqual(step.clipped_grad_norm, self.cal.grad_clip_norm, places=11)

    def test_rpm_decay_scheduler_lowers_lr_at_high_rpm(self) -> None:
        lr_idle = self.accum.compute_rpm_decayed_lr(3000.0, self.cal)
        lr_takeoff = self.accum.compute_rpm_decayed_lr(13000.0, self.cal)
        self.assertGreater(lr_idle, lr_takeoff)
        self.assertGreater(lr_takeoff, 0.0)

    def test_all_masked_bucket_skips_update_cleanly(self) -> None:
        frames = [
            StationFrame("pad", 1, "ST-01", 0, 8000.0, 500, 1450.0, 40.0, 68.0, 0.5, is_padding=True),
        ]
        shard = self._build_shard(frames, self.cal, (0.1, 0.2, 0.3, 0.4))
        self.accum.open_bucket("empty", self.cal)
        self.accum.fold_shard("empty", shard, self.cal)
        step = self.accum.finalize_step("empty", (0.1, 0.2, 0.3, 0.4), self.cal)
        self.assertTrue(step.skipped_empty)
        self.assertEqual(step.weight_delta, (0.0, 0.0, 0.0, 0.0))
        self.assertEqual(step.updated_weights, (0.1, 0.2, 0.3, 0.4))

    def test_calibration_rollback_purges_stale_buckets_and_blocks_stale_shards(self) -> None:
        frames = [StationFrame("a1", 1, "ST-01", 0, 8200.0, 500, 1450.0, 42.0, 68.0, 0.3)]
        shard_v1 = self._build_shard(frames, self.cal)
        self.accum.open_bucket("b-v1", self.cal)
        self.accum.fold_shard("b-v1", shard_v1, self.cal)

        cal_v2 = CalibrationVersion(version_id="cal-v2.0", nominal_clearance_um=1410.0)
        purged = self.accum.sync_calibration(cal_v2)
        self.assertEqual(purged, 1)
        self.assertEqual(self.accum.active_bucket_ids(), ())
        with self.assertRaises(StaleAccumulatorError):
            self.accum.fold_shard("b-v2", shard_v1, cal_v2)

    def test_missing_bucket_and_invalid_weights_raise_error(self) -> None:
        with self.assertRaises(GradientAccumError):
            self.accum.finalize_step("nonexistent", (0.0, 0.0, 0.0, 0.0), self.cal)
        with self.assertRaises(GradientAccumError):
            self.accum.finalize_step("nonexistent", (0.0, 0.0), self.cal)
        clipped, _, _, flagged = self.accum.clip_gradient_vector((math.nan, 1.0, 0.0, 0.0), 1.0)
        self.assertTrue(flagged)
        self.assertEqual(clipped, (0.0, 0.0, 0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
