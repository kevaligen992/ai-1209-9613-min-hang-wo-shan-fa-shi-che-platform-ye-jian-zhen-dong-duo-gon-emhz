from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path

from turbofan_tip_vib.hangar_wal_store import (
    BatchCommitRecord,
    CalibrationNotFoundError,
    CalibrationVersion,
    HangarWalStore,
    IdempotencyConflictError,
    OptimisticLockError,
    QuarantineRecord,
)


class TestHangarWalStore(unittest.TestCase):
    def test_wal_journal_mode_enabled_on_disk_store(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "hangar_ledger.sqlite3"
            store = HangarWalStore(db_path=db_path)
            try:
                conn = sqlite3.connect(db_path)
                mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
                conn.close()
                self.assertEqual(str(mode).lower(), "wal")
            finally:
                store.close()

    def test_optimistic_lock_rejects_stale_revision(self) -> None:
        store = HangarWalStore(":memory:")
        try:
            cal = store.get_active_calibration()
            rec = BatchCommitRecord(
                idempotency_key="k1",
                version_id=cal.version_id,
                config_digest=cal.config_digest,
                frame_seqs=(10,),
                sample_count=4,
                weight_delta=(0.1, -0.02, 0.03, 0.01),
                payload_digest="dig-1",
            )
            out = store.commit_batch(rec, expected_lock_rev=1)
            self.assertEqual(out.lock_rev, 2)

            rec2 = BatchCommitRecord(
                idempotency_key="k2",
                version_id=cal.version_id,
                config_digest=cal.config_digest,
                frame_seqs=(11,),
                sample_count=4,
                weight_delta=(0.1, 0.0, 0.0, 0.0),
                payload_digest="dig-2",
            )
            with self.assertRaises(OptimisticLockError):
                store.commit_batch(rec2, expected_lock_rev=1)
        finally:
            store.close()

    def test_idempotency_dedup_and_conflict(self) -> None:
        store = HangarWalStore(":memory:")
        try:
            cal = store.get_active_calibration()
            rec = BatchCommitRecord(
                idempotency_key="idem-42",
                version_id=cal.version_id,
                config_digest=cal.config_digest,
                frame_seqs=(101,),
                sample_count=6,
                weight_delta=(0.05, 0.02, -0.01, 0.04),
                payload_digest="payload-abc",
            )
            first = store.commit_batch(rec, expected_lock_rev=1)
            self.assertFalse(first.deduplicated)

            replay = store.commit_batch(rec, expected_lock_rev=1)
            self.assertTrue(replay.deduplicated)
            self.assertEqual(replay.lock_rev, first.lock_rev)
            self.assertEqual(replay.weights, first.weights)

            mutated = BatchCommitRecord(
                idempotency_key="idem-42",
                version_id=cal.version_id,
                config_digest=cal.config_digest,
                frame_seqs=(101,),
                sample_count=6,
                weight_delta=(0.99, 0.0, 0.0, 0.0),
                payload_digest="payload-mutated",
            )
            with self.assertRaises(IdempotencyConflictError):
                store.commit_batch(mutated, expected_lock_rev=first.lock_rev)
        finally:
            store.close()

    def test_late_frame_retraction_rebuilds_exact_weights(self) -> None:
        store = HangarWalStore(":memory:")
        try:
            cal = store.get_active_calibration()
            r1 = store.commit_batch(
                BatchCommitRecord(
                    idempotency_key="f-200",
                    version_id=cal.version_id,
                    config_digest=cal.config_digest,
                    frame_seqs=(200,),
                    sample_count=5,
                    weight_delta=(0.12, -0.04, 0.08, 0.02),
                    payload_digest="d-200",
                ),
                expected_lock_rev=1,
            )
            r2 = store.commit_batch(
                BatchCommitRecord(
                    idempotency_key="f-201",
                    version_id=cal.version_id,
                    config_digest=cal.config_digest,
                    frame_seqs=(201,),
                    sample_count=7,
                    weight_delta=(0.08, 0.04, -0.02, 0.03),
                    payload_digest="d-201",
                ),
                expected_lock_rev=r1.lock_rev,
            )
            retracted = store.retract_late_frame(200, "corrupt_optic_probe", expected_lock_rev=r2.lock_rev)
            self.assertEqual(retracted.retracted_commits, 1)
            self.assertEqual(retracted.total_samples, 7)
            self.assertAlmostEqual(retracted.weights[0], 0.08, places=12)
            self.assertAlmostEqual(retracted.weights[1], 0.04, places=12)
            self.assertTrue(store.is_frame_retracted(200))
        finally:
            store.close()

    def test_calibration_rollback_isolates_superseded_commits(self) -> None:
        store = HangarWalStore(":memory:")
        try:
            cal1 = store.get_active_calibration()
            c1 = store.commit_batch(
                BatchCommitRecord(
                    idempotency_key="v1-b1",
                    version_id=cal1.version_id,
                    config_digest=cal1.config_digest,
                    frame_seqs=(10,),
                    sample_count=4,
                    weight_delta=(0.2, 0.1, 0.0, 0.0),
                    payload_digest="p1",
                ),
                expected_lock_rev=1,
            )
            cal2 = CalibrationVersion(version_id="cal-v2.0", nominal_clearance_um=1410.0, base_lr=0.08)
            rev2 = store.register_calibration(cal2, activate=True, expected_lock_rev=c1.lock_rev)
            c2 = store.commit_batch(
                BatchCommitRecord(
                    idempotency_key="v2-b1",
                    version_id=cal2.version_id,
                    config_digest=cal2.config_digest,
                    frame_seqs=(11,),
                    sample_count=8,
                    weight_delta=(0.5, 0.5, 0.5, 0.5),
                    payload_digest="p2",
                ),
                expected_lock_rev=rev2,
            )
            rb = store.rollback_calibration(cal1.version_id, expected_lock_rev=c2.lock_rev)
            self.assertEqual(rb.active_version, cal1.version_id)
            self.assertEqual(rb.isolated_commits, 1)
            self.assertEqual(rb.total_samples, 4)
            self.assertAlmostEqual(rb.weights[0], 0.2, places=12)
        finally:
            store.close()

    def test_rollback_unknown_version_and_quarantine_logging(self) -> None:
        store = HangarWalStore(":memory:")
        try:
            with self.assertRaises(CalibrationNotFoundError):
                store.rollback_calibration("cal-missing", expected_lock_rev=1)
            store.record_quarantine(
                QuarantineRecord(frame_seq=305, version_id="cal-v1.0", reason="stale_digest", detail={"k": "v"})
            )
            items = store.list_quarantines()
            self.assertEqual(len(items), 1)
            self.assertEqual(items[0].frame_seq, 305)
        finally:
            store.close()


if __name__ == "__main__":
    unittest.main()
