from __future__ import annotations

import random
import unittest

from turbofan_tip_vib.blade_gap_masker import BladeGapMaskerService
from turbofan_tip_vib.flutter_shard_sum import (
    FlutterShardSumService,
    ShardDigestConflictError,
    ShardReductionError,
)
from turbofan_tip_vib.hangar_wal_store import CalibrationVersion
from turbofan_tip_vib.testcell_vib_feed import StationFrame, TestcellVibFeedService


class TestFlutterShardSum(unittest.TestCase):
    def setUp(self) -> None:
        self.feed = TestcellVibFeedService()
        self.masker = BladeGapMaskerService()
        self.reducer = FlutterShardSumService()
        self.cal = CalibrationVersion(version_id="cal-v1.0")
        self.weights = (0.12, -0.08, 0.25, 0.09)

    def _make_scaled(self, count: int) -> tuple:
        stations = ("ST-04", "ST-01", "ST-03", "ST-02")
        raw = [
            StationFrame(
                sample_id=f"s-{i:03d}",
                frame_seq=20 + (i // 4),
                station_id=stations[i % 4],
                blade_index=i % 12,
                rpm=8100.0 + i * 25.0,
                capture_ts_ms=1000 + i,
                tip_clearance_um=1435.0 + (i % 7) * 4.5,
                vib_amp_um=39.0 + (i % 5) * 2.1,
                harmonic_db=65.0 + (i % 6) * 1.8,
                flutter_label=0.2 + 0.02 * (i % 5),
                probe_online=(i % 9 != 8),
            )
            for i in range(count)
        ]
        rep = self.feed.ingest_frames(raw, self.cal, window_cutoff_ms=5000)
        return self.masker.scale_and_mask_batch(rep.frames, self.cal).features

    def test_permutation_invariance_across_random_station_orders(self) -> None:
        feats = list(self._make_scaled(24))
        base = self.reducer.reduce_shard(feats, self.weights, shard_id="base")
        for seed in (1, 7, 99):
            perm = list(feats)
            random.Random(seed).shuffle(perm)
            cand = self.reducer.reduce_shard(perm, self.weights, shard_id=f"perm-{seed}")
            self.assertEqual(cand.canonical_digest, base.canonical_digest)
            for a, b in zip(cand.mean_gradient_tuple(), base.mean_gradient_tuple()):
                self.assertAlmostEqual(a, b, places=13)

    def test_multi_shard_merge_matches_single_shard(self) -> None:
        feats = list(self._make_scaled(20))
        full = self.reducer.reduce_shard(feats, self.weights, shard_id="full")
        s1 = self.reducer.reduce_shard(feats[:7], self.weights, shard_id="p1")
        s2 = self.reducer.reduce_shard(feats[7:13], self.weights, shard_id="p2")
        s3 = self.reducer.reduce_shard(feats[13:], self.weights, shard_id="p3")
        merged = self.reducer.merge_shards((s3, s1, s2), target_shard_id="merged")
        self.assertEqual(merged.active_count, full.active_count)
        for a, b in zip(merged.mean_gradient_tuple(), full.mean_gradient_tuple()):
            self.assertAlmostEqual(a, b, places=13)

    def test_exact_decimal_accumulation_eliminates_thousand_step_drift(self) -> None:
        vals = [0.1] * 1000
        masks = [True] * 1000
        total = self.reducer.reduce_exact_decimal_sum(vals, masks, quantum="1e-9")
        self.assertEqual(total, 100.0)

    def test_empty_and_all_masked_shards_safe(self) -> None:
        empty = self.reducer.reduce_shard((), self.weights, shard_id="empty")
        self.assertEqual(empty.active_count, 0)
        self.assertEqual(empty.mean_gradient_tuple(), (0.0, 0.0, 0.0, 0.0))
        self.assertEqual(empty.feature_means(), (0.0, 0.0, 0.0, 0.0))

    def test_conflicting_calibration_shards_rejected_on_merge(self) -> None:
        feats = self._make_scaled(6)
        s1 = self.reducer.reduce_shard(feats[:3], self.weights, shard_id="s1")
        cal2 = CalibrationVersion(version_id="cal-v2.0", nominal_clearance_um=1410.0)
        raw2 = [StationFrame("x1", 50, "ST-01", 0, 8200.0, 1000, 1440.0, 41.0, 67.0, 0.3)]
        rep2 = self.feed.ingest_frames(raw2, cal2, window_cutoff_ms=2000)
        feats2 = self.masker.scale_and_mask_batch(rep2.frames, cal2).features
        s2 = self.reducer.reduce_shard(feats2, self.weights, shard_id="s2")
        with self.assertRaises(ShardDigestConflictError):
            self.reducer.merge_shards((s1, s2))

    def test_non_finite_feature_raises_shard_reduction_error(self) -> None:
        feats = list(self._make_scaled(2))
        bad_feat = type(feats[0])(
            sample_id="bad",
            frame_seq=1,
            station_id="ST-01",
            blade_index=0,
            rpm=8000.0,
            rpm_band="climb",
            clearance_z=float("inf"),
            amp_z=0.0,
            harmonic_z=0.0,
            flutter_label=0.2,
            weight=1.0,
            active_mask=True,
            calibration_rev=self.cal.version_id,
            config_digest=self.cal.config_digest,
        )
        with self.assertRaises(ShardReductionError):
            self.reducer.reduce_shard([bad_feat], self.weights)


if __name__ == "__main__":
    unittest.main()
