from __future__ import annotations

import math
import unittest

from turbofan_tip_vib.blade_gap_masker import (
    BladeGapMaskerService,
    CalibrationMismatchError,
)
from turbofan_tip_vib.hangar_wal_store import CalibrationVersion
from turbofan_tip_vib.testcell_vib_feed import StationFrame, TestcellVibFeedService


class TestBladeGapMasker(unittest.TestCase):
    def setUp(self) -> None:
        self.feed = TestcellVibFeedService()
        self.masker = BladeGapMaskerService()
        self.cal = CalibrationVersion(version_id="cal-v1.0")

    def test_large_dc_offset_variance_stays_positive_and_accurate(self) -> None:
        values = [100_000.0 + i * 0.002 for i in range(10)] + [-9999.0, 999999.0]
        masks = [True] * 10 + [False, False]
        normed, summary = self.masker.normalize_offset_batch(values, masks, variance_floor=1e-12)
        self.assertFalse(summary.all_masked)
        self.assertFalse(summary.zero_variance)
        self.assertAlmostEqual(summary.mean, 100_000.009, places=9)
        self.assertAlmostEqual(summary.variance, 0.000033, places=9)
        self.assertTrue(all(math.isfinite(v) for v in normed))
        self.assertEqual(normed[10], 0.0)
        self.assertEqual(normed[11], 0.0)

    def test_zero_variance_flatline_channel_does_not_divide_by_zero(self) -> None:
        values = [1450.0, 1450.0, 1450.0, 1450.0]
        masks = [True, True, True, True]
        normed, summary = self.masker.normalize_offset_batch(values, masks, variance_floor=1e-12)
        self.assertTrue(summary.zero_variance)
        self.assertEqual(summary.variance, 0.0)
        self.assertEqual(normed, (0.0, 0.0, 0.0, 0.0))

    def test_all_masked_batch_yields_exact_zero_without_nan(self) -> None:
        raw = [
            StationFrame("p1", 1, "ST-01", 0, 8000.0, 100, 1450.0, 40.0, 68.0, 0.5, is_padding=True),
            StationFrame("p2", 1, "ST-02", 1, 8000.0, 100, 1450.0, 40.0, 68.0, 0.5, probe_online=False),
        ]
        feed_rep = self.feed.ingest_frames(raw, self.cal, window_cutoff_ms=200)
        masked = self.masker.scale_and_mask_batch(feed_rep.frames, self.cal)
        self.assertTrue(masked.all_masked)
        self.assertEqual(masked.active_count, 0)
        for feat in masked.features:
            self.assertEqual(feat.feature_vector(), (0.0, 0.0, 0.0, 0.0))
            self.assertEqual(feat.weight, 0.0)

    def test_padding_slots_do_not_shift_active_channel_moments(self) -> None:
        clean_raw = [
            StationFrame("a1", 1, "ST-01", 0, 8200.0, 100, 1440.0, 42.0, 66.0, 0.2),
            StationFrame("a2", 1, "ST-02", 1, 8200.0, 100, 1460.0, 48.0, 70.0, 0.4),
        ]
        padded_raw = clean_raw + [
            StationFrame("pad1", 1, "ST-99", 9, 8200.0, 100, 5000.0, 900.0, 150.0, 1.0, is_padding=True),
            StationFrame("fut1", 1, "ST-98", 8, 8200.0, 999, 5000.0, 900.0, 150.0, 1.0),
        ]
        rep_clean = self.feed.ingest_frames(clean_raw, self.cal, window_cutoff_ms=200)
        rep_pad = self.feed.ingest_frames(padded_raw, self.cal, window_cutoff_ms=200)
        m_clean = self.masker.scale_and_mask_batch(rep_clean.frames, self.cal)
        m_pad = self.masker.scale_and_mask_batch(rep_pad.frames, self.cal)
        self.assertAlmostEqual(m_clean.clearance_moment.mean, m_pad.clearance_moment.mean, places=12)
        self.assertAlmostEqual(m_clean.amp_moment.variance, m_pad.amp_moment.variance, places=12)

    def test_stale_calibration_frame_rejected_with_mismatch_error(self) -> None:
        cal_v2 = CalibrationVersion(version_id="cal-v2.0", nominal_clearance_um=1400.0)
        raw = [StationFrame("a1", 1, "ST-01", 0, 8200.0, 100, 1440.0, 42.0, 66.0, 0.2)]
        rep_v1 = self.feed.ingest_frames(raw, self.cal, window_cutoff_ms=200)
        with self.assertRaises(CalibrationMismatchError):
            self.masker.scale_and_mask_batch(rep_v1.frames, cal_v2)

    def test_calibration_digest_switch_clears_station_cache(self) -> None:
        raw = [StationFrame("a1", 1, "ST-01", 0, 8200.0, 100, 1440.0, 42.0, 66.0, 0.2)]
        rep = self.feed.ingest_frames(raw, self.cal, window_cutoff_ms=200)
        self.masker.scale_and_mask_batch(rep.frames, self.cal)
        self.assertIn("ST-01", self.masker.cached_station_snapshot(self.cal.config_digest))

        cal_v2 = CalibrationVersion(version_id="cal-v2.0", nominal_clearance_um=1410.0)
        changed = self.masker.sync_calibration_digest(cal_v2)
        self.assertTrue(changed)
        self.assertEqual(self.masker.cached_station_snapshot(self.cal.config_digest), {})
        self.assertEqual(self.masker.cached_station_snapshot(cal_v2.config_digest), {})


if __name__ == "__main__":
    unittest.main()
