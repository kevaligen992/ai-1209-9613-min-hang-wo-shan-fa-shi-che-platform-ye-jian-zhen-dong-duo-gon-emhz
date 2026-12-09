from __future__ import annotations

import math
import unittest

from turbofan_tip_vib.blade_gap_masker import BladeGapMaskerService
from turbofan_tip_vib.flutter_shard_sum import FlutterShardSumService
from turbofan_tip_vib.hangar_wal_store import CalibrationVersion, HangarWalStore
from turbofan_tip_vib.harmonic_outlier_gate import (
    HarmonicOutlierGateService,
    StaleVersionGateError,
)
from turbofan_tip_vib.rotor_grad_accum import RotorGradAccumService
from turbofan_tip_vib.testcell_vib_feed import StationFrame, TestcellVibFeedService


class TestHarmonicOutlierGate(unittest.TestCase):
    def setUp(self) -> None:
        self.store = HangarWalStore(":memory:")
        self.cal = self.store.get_active_calibration()
        self.feed = TestcellVibFeedService()
        self.masker = BladeGapMaskerService()
        self.reducer = FlutterShardSumService()
        self.accum = RotorGradAccumService()
        self.gate = HarmonicOutlierGateService()

    def tearDown(self) -> None:
        self.store.close()

    def _run_step(self, frames: list[StationFrame], cal: CalibrationVersion):
        rep = self.feed.ingest_frames(frames, cal, window_cutoff_ms=10_000)
        masked = self.masker.scale_and_mask_batch(rep.frames, cal)
        shard = self.reducer.reduce_shard(
            masked.features,
            (0.0, 0.0, 0.0, 0.0),
            shard_id="gate-test",
            calibration_rev=cal.version_id,
            config_digest=cal.config_digest,
        )
        self.accum.open_bucket("gate-test", cal)
        self.accum.fold_shard("gate-test", shard, cal)
        step = self.accum.finalize_step("gate-test", (0.0, 0.0, 0.0, 0.0), cal)
        return shard, step

    def test_extreme_surge_logits_never_overflow_or_produce_nan(self) -> None:
        report = self.gate.compute_harmonic_risk_weights(
            station_ids=("ST-01", "ST-02", "ST-03", "ST-04"),
            harmonic_logits=(500.0, 499.0, -500.0, 120.0),
            active_masks=(True, True, True, False),
        )
        self.assertFalse(report.all_masked)
        self.assertTrue(math.isfinite(report.log_partition))
        self.assertTrue(all(math.isfinite(p) for p in report.probabilities))
        self.assertEqual(report.probabilities[3], 0.0)
        self.assertAlmostEqual(sum(report.probabilities), 1.0, places=12)

    def test_all_masked_harmonic_logits_yield_zero_probabilities(self) -> None:
        report = self.gate.compute_harmonic_risk_weights(
            station_ids=("ST-01", "ST-02"),
            harmonic_logits=(400.0, -400.0),
            active_masks=(False, False),
        )
        self.assertTrue(report.all_masked)
        self.assertEqual(report.probabilities, (0.0, 0.0))
        self.assertEqual(report.log_partition, 0.0)

    def test_burst_outlier_station_is_damped_not_dropped(self) -> None:
        frames = [
            StationFrame("b1", 10, "ST-01", 0, 9500.0, 500, 1450.0, 42.0, 130.0, 0.9),
            StationFrame("b2", 10, "ST-02", 1, 9500.0, 500, 1450.0, 42.0, 132.0, 0.9),
        ]
        shard, step = self._run_step(frames, self.cal)
        snap = self.store.get_ledger_snapshot()
        res = self.gate.evaluate_admission(shard, step, self.cal, snap, frame_seqs=(10,))
        self.assertTrue(res.admitted)
        self.assertEqual(res.damped_stations, ("ST-01", "ST-02"))
        self.assertTrue(all(d.damped for d in res.station_decisions))

    def test_stale_calibration_update_blocked_after_upgrade(self) -> None:
        frames = [StationFrame("n1", 10, "ST-01", 0, 8200.0, 500, 1450.0, 42.0, 68.0, 0.3)]
        shard_v1, step_v1 = self._run_step(frames, self.cal)

        cal_v2 = CalibrationVersion(version_id="cal-v2.0", nominal_clearance_um=1410.0)
        self.store.register_calibration(cal_v2, activate=True, expected_lock_rev=1)
        snap_v2 = self.store.get_ledger_snapshot()

        with self.assertRaises(StaleVersionGateError):
            self.gate.evaluate_admission(shard_v1, step_v1, self.cal, snap_v2, frame_seqs=(10,))

    def test_retracted_frame_quarantined_and_blocked(self) -> None:
        frames = [StationFrame("n1", 404, "ST-01", 0, 8200.0, 500, 1450.0, 42.0, 68.0, 0.3)]
        shard, step = self._run_step(frames, self.cal)
        snap = self.store.get_ledger_snapshot()
        res = self.gate.evaluate_admission(
            shard, step, self.cal, snap, frame_seqs=(404,), retracted_seqs={404}
        )
        self.assertFalse(res.admitted)
        self.assertIn("retracted_frame:404", res.quarantined_reasons)

    def test_version_sync_clears_damped_station_history(self) -> None:
        frames = [StationFrame("b1", 10, "ST-01", 0, 9500.0, 500, 1450.0, 42.0, 130.0, 0.9)]
        shard, step = self._run_step(frames, self.cal)
        snap1 = self.store.get_ledger_snapshot()
        self.gate.evaluate_admission(shard, step, self.cal, snap1, frame_seqs=(10,))
        self.assertIn("ST-01", self.gate.damped_station_counts(self.cal.config_digest))

        cal_v2 = CalibrationVersion(version_id="cal-v2.0", nominal_clearance_um=1410.0)
        self.store.register_calibration(cal_v2, activate=True, expected_lock_rev=snap1.lock_rev)
        snap2 = self.store.get_ledger_snapshot()
        self.gate.sync_ledger_version(snap2)
        self.assertEqual(self.gate.damped_station_counts(self.cal.config_digest), {})


if __name__ == "__main__":
    unittest.main()
