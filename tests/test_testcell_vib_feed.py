from __future__ import annotations

import math
import unittest

from turbofan_tip_vib.hangar_wal_store import CalibrationVersion
from turbofan_tip_vib.testcell_vib_feed import (
    StationFrame,
    StridedDaqBuffer,
    TestcellVibFeedService,
)


class TestTestcellVibFeed(unittest.TestCase):
    def setUp(self) -> None:
        self.feed = TestcellVibFeedService()
        self.cal = CalibrationVersion(version_id="cal-v1.0")

    def test_future_window_fence_masks_post_cutoff_frames(self) -> None:
        frames = [
            StationFrame("s1", 10, "ST-01", 0, 8200.0, 1000, 1450.0, 40.0, 67.0, 0.3),
            StationFrame("s2", 11, "ST-02", 1, 8300.0, 1001, 1455.0, 42.0, 68.0, 0.4),
        ]
        report = self.feed.ingest_frames(frames, self.cal, window_cutoff_ms=1000)
        self.assertEqual(report.active_count, 1)
        self.assertEqual(report.future_fenced_count, 1)
        self.assertTrue(report.frames[0].active_mask)
        self.assertFalse(report.frames[1].active_mask)
        self.assertEqual(report.frames[1].mask_reason, "future_window_fence")
        self.assertEqual(report.frames[1].tip_clearance_um, 0.0)

    def test_strided_transposed_daq_buffer_matches_row_major(self) -> None:
        # 3 stations x 6 channels: [blade_idx, clearance, vib_amp, harmonic_db, label, online]
        rows = [
            [0.0, 1445.0, 41.0, 67.5, 0.25, 1.0],
            [1.0, 1452.0, 43.0, 69.0, 0.35, 1.0],
            [2.0, 1460.0, 39.5, 66.2, 0.18, 0.0],
        ]
        row_major_flat = tuple(v for r in rows for v in r)
        col_major_flat = tuple(rows[s][c] for c in range(6) for s in range(3))

        buf_row = StridedDaqBuffer(
            data=row_major_flat,
            num_stations=3,
            num_channels=6,
            row_stride=6,
            col_stride=1,
            station_ids=("ST-01", "ST-02", "ST-03"),
            frame_seq=50,
            rpm=9100.0,
            capture_ts_ms=2500,
        )
        buf_col = StridedDaqBuffer(
            data=col_major_flat,
            num_stations=3,
            num_channels=6,
            row_stride=1,
            col_stride=3,
            station_ids=("ST-01", "ST-02", "ST-03"),
            frame_seq=50,
            rpm=9100.0,
            capture_ts_ms=2500,
        )
        f_row = self.feed.extract_strided_station_matrix(buf_row)
        f_col = self.feed.extract_strided_station_matrix(buf_col)
        self.assertEqual(f_row, f_col)
        self.assertFalse(f_col[2].probe_online)

    def test_blind_zone_padding_and_missing_sentinels_zeroed(self) -> None:
        frames = [
            StationFrame("ok", 1, "ST-01", 0, 8000.0, 500, 1450.0, 40.0, 68.0, 0.2),
            StationFrame("pad", 1, "ST-02", 1, 8000.0, 500, 1450.0, 40.0, 68.0, 0.2, is_padding=True),
            StationFrame("off", 1, "ST-03", 2, 8000.0, 500, 1450.0, 40.0, 68.0, 0.2, probe_online=False),
            StationFrame("sent", 1, "ST-04", 3, 8000.0, 500, -9999.0, 40.0, 68.0, 0.2),
            StationFrame("nanv", 1, "ST-05", 4, 8000.0, 500, 1450.0, math.nan, 68.0, 0.2),
        ]
        report = self.feed.ingest_frames(frames, self.cal, window_cutoff_ms=1000)
        self.assertEqual(report.active_count, 1)
        self.assertEqual(report.masked_count, 4)
        self.assertEqual(report.reason_counts["padding_slot"], 1)
        self.assertEqual(report.reason_counts["blind_zone_offline"], 1)
        self.assertEqual(report.reason_counts["missing_sentinel"], 2)

    def test_retracted_frame_seq_marked_inactive_at_feed(self) -> None:
        frames = [
            StationFrame("a", 77, "ST-01", 0, 7500.0, 500, 1440.0, 41.0, 66.0, 0.3),
            StationFrame("b", 78, "ST-01", 1, 7500.0, 500, 1442.0, 42.0, 67.0, 0.3),
        ]
        report = self.feed.ingest_frames(frames, self.cal, window_cutoff_ms=1000, retracted_seqs={77})
        self.assertEqual(report.active_count, 1)
        self.assertEqual(report.frames[0].mask_reason, "retracted_frame")
        self.assertTrue(report.frames[1].active_mask)

    def test_rpm_band_classification_and_window_slicing(self) -> None:
        frames = [
            StationFrame("s1", 1, "ST-02", 0, 3200.0, 100, 1450.0, 35.0, 61.0, 0.1),
            StationFrame("s2", 1, "ST-01", 0, 7600.0, 100, 1445.0, 42.0, 68.0, 0.3),
            StationFrame("s3", 1, "ST-03", 0, 13900.0, 100, 1410.0, 55.0, 78.0, 0.8),
        ]
        report = self.feed.ingest_frames(frames, self.cal, window_cutoff_ms=200)
        self.assertEqual([f.rpm_band for f in report.frames], ["idle", "climb", "takeoff"])
        windowed = self.feed.slice_rpm_window(report.frames, 7000.0, 14000.0)
        self.assertEqual([f.sample_id for f in windowed], ["s2", "s3"])

    def test_micro_batch_split_bounds(self) -> None:
        frames = [
            StationFrame(f"s{i}", 1, "ST-01", i, 8000.0, 100, 1450.0, 40.0, 68.0, 0.2)
            for i in range(7)
        ]
        report = self.feed.ingest_frames(frames, self.cal, window_cutoff_ms=500)
        batches = self.feed.split_micro_batches(report.frames, batch_size=3)
        self.assertEqual([len(b) for b in batches], [3, 3, 1])
        with self.assertRaises(ValueError):
            self.feed.split_micro_batches(report.frames, batch_size=0)


if __name__ == "__main__":
    unittest.main()
