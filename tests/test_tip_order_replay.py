from __future__ import annotations

import unittest

from turbofan_tip_vib.hangar_wal_store import CalibrationVersion
from turbofan_tip_vib.tip_order_replay import TipOrderReplayService


class TestTipOrderReplay(unittest.TestCase):
    def setUp(self) -> None:
        self.replay = TipOrderReplayService()
        self.cal = CalibrationVersion(version_id="cal-v1.0")

    def test_single_micro_full_shuffle_shard_pad_parity(self) -> None:
        frames = self.replay.generate_synthetic_frames(36, seed=9613, include_faults=True)
        report = self.replay.verify_order_and_split_parity(frames, self.cal, window_cutoff_ms=500_000)
        self.assertTrue(report.all_passed)
        self.assertLessEqual(report.single_vs_full_max_diff, 1e-11)
        self.assertLessEqual(report.micro_vs_full_max_diff, 1e-11)
        self.assertLessEqual(report.shuffle_vs_full_max_diff, 1e-11)
        self.assertLessEqual(report.sharded_vs_full_max_diff, 1e-11)
        self.assertLessEqual(report.padded_vs_clean_max_diff, 1e-11)

    def test_parity_with_different_shuffle_seeds(self) -> None:
        frames = self.replay.generate_synthetic_frames(25, seed=77, include_faults=True)
        r1 = self.replay.verify_order_and_split_parity(frames, self.cal, seed=11)
        r2 = self.replay.verify_order_and_split_parity(frames, self.cal, seed=999)
        self.assertTrue(r1.all_passed)
        self.assertTrue(r2.all_passed)
        self.assertEqual(r1.reference_weights, r2.reference_weights)

    def test_empty_frames_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            self.replay.verify_order_and_split_parity((), self.cal)

    def test_synthetic_generator_includes_blind_and_padding_faults(self) -> None:
        frames = self.replay.generate_synthetic_frames(50, seed=123, include_faults=True)
        self.assertEqual(len(frames), 50)
        self.assertTrue(any(not f.probe_online for f in frames))
        self.assertTrue(any(f.is_padding for f in frames))

    def test_linear_bench_probe_collects_tracemalloc_and_latency(self) -> None:
        bench = self.replay.run_linear_bench(items=120, batch_size=16, calibration=self.cal)
        self.assertEqual(bench.items, 120)
        self.assertGreater(bench.batches, 1)
        self.assertGreater(bench.throughput_items_per_sec, 0.0)
        self.assertGreaterEqual(bench.p95_batch_ms, 0.0)
        self.assertGreater(bench.peak_memory_kb, 0.0)

    def test_linear_bench_memory_scales_boundedly(self) -> None:
        small = self.replay.run_linear_bench(items=60, batch_size=15, calibration=self.cal)
        larger = self.replay.run_linear_bench(items=180, batch_size=15, calibration=self.cal)
        self.assertLess(larger.peak_memory_kb, max(small.peak_memory_kb * 6.0, 512.0))


if __name__ == "__main__":
    unittest.main()
