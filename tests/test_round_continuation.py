from __future__ import annotations

import random
import tempfile
import threading
import unittest
from pathlib import Path

from turbofan_tip_vib.coordinator import TestcellCoordinator
from turbofan_tip_vib.hangar_wal_store import (
    CalibrationVersion,
    IdempotencyConflictError,
    RoundNotFoundError,
    RoundPublishError,
    RoundStateError,
)
from turbofan_tip_vib.harmonic_outlier_gate import StaleVersionGateError
from turbofan_tip_vib.http_api import TipVibRouter
from turbofan_tip_vib.testcell_vib_feed import StationFrame

CAL = CalibrationVersion(version_id="cal-v1.0")


def _frames(coord: TestcellCoordinator, count: int, seed: int, base_ts_ms: int = 2000, start_seq: int = 900):
    return coord.replay.generate_synthetic_frames(
        count, seed=seed, base_ts_ms=base_ts_ms, include_faults=True, start_frame_seq=start_seq
    )


def _cutoff(count: int, base_ts_ms: int = 2000) -> int:
    return base_ts_ms + count * 5 + 10_000


class TestRoundContinuationParity(unittest.TestCase):
    def setUp(self) -> None:
        self.gen = TestcellCoordinator(":memory:", default_calibration=CAL)

    def tearDown(self) -> None:
        self.gen.close()

    def _reference(self, frames, cutoff: int, pre_frames=None):
        ref = TestcellCoordinator(":memory:", default_calibration=CAL)
        try:
            if pre_frames is not None:
                ref.ingest_and_update(pre_frames, "pre", window_cutoff_ms=cutoff, batch_size=8)
            ref.ingest_and_update(frames, "ref-full", window_cutoff_ms=cutoff, batch_size=len(frames))
            snap = ref.snapshot()
            return snap.weights, snap.total_samples
        finally:
            ref.close()

    def _run_round(self, coord, round_id, frames, cutoff, split_sizes, seed, batch_size=4, pre_frames=None, stations=None):
        if pre_frames is not None:
            coord.ingest_and_update(pre_frames, "pre", window_cutoff_ms=cutoff, batch_size=8)
        expected = stations if stations is not None else tuple(sorted({f.station_id for f in frames}))
        coord.open_round(round_id, expected_stations=expected)
        shuffled = list(frames)
        random.Random(seed).shuffle(shuffled)
        chunks = []
        pos = 0
        for size in split_sizes:
            chunks.append(shuffled[pos : pos + size])
            pos += size
        if pos < len(shuffled):
            chunks.append(shuffled[pos:])
        for idx, chunk in enumerate(chunks):
            if chunk:
                coord.ingest_round_chunk(round_id, chunk, chunk_key=f"ck-{idx}", window_cutoff_ms=cutoff, batch_size=batch_size)
        return coord.publish_round(round_id)

    def test_arbitrary_splits_and_shuffles_match_full_batch(self) -> None:
        frames = _frames(self.gen, 44, seed=9613)
        cutoff = _cutoff(44)
        ref_weights, ref_samples = self._reference(frames, cutoff)
        split_plans = [(1,), (3,), (len(frames),), (5, 1, 9), (7, 13, 2, 22)]
        for idx, sizes in enumerate(split_plans):
            coord = TestcellCoordinator(":memory:", default_calibration=CAL)
            try:
                pub = self._run_round(coord, f"r-{idx}", frames, cutoff, sizes, seed=100 + idx)
                self.assertEqual(pub.weights, ref_weights, f"split plan {sizes} diverged")
                self.assertEqual(coord.snapshot().total_samples, ref_samples)
            finally:
                coord.close()

    def test_round_parity_on_nonzero_base_weights(self) -> None:
        pre = _frames(self.gen, 18, seed=11, start_seq=100)
        frames = _frames(self.gen, 40, seed=22, base_ts_ms=5000, start_seq=500)
        cutoff = _cutoff(40, base_ts_ms=5000)
        ref_weights, _ = self._reference(frames, cutoff, pre_frames=pre)
        coord = TestcellCoordinator(":memory:", default_calibration=CAL)
        try:
            pub = self._run_round(coord, "r-base", frames, cutoff, (6, 14), seed=5, pre_frames=pre)
            self.assertEqual(pub.weights, ref_weights)
        finally:
            coord.close()

    def test_retry_same_chunk_is_deduplicated(self) -> None:
        frames = _frames(self.gen, 24, seed=313)
        cutoff = _cutoff(24)
        coord = TestcellCoordinator(":memory:", default_calibration=CAL)
        try:
            coord.open_round("r1", expected_stations=())
            first = coord.ingest_round_chunk("r1", frames[:10], chunk_key="a", window_cutoff_ms=cutoff)
            self.assertFalse(first.deduplicated)
            again = coord.ingest_round_chunk("r1", frames[:10], chunk_key="a", window_cutoff_ms=cutoff)
            self.assertTrue(again.deduplicated)
            self.assertEqual(again.active_count, first.active_count)
            self.assertEqual(again.chunks_committed, first.chunks_committed)
            status = coord.round_status("r1")
            self.assertEqual(status.chunks_committed, 1)
        finally:
            coord.close()

    def test_resplit_retry_does_not_double_record(self) -> None:
        frames = _frames(self.gen, 30, seed=414)
        cutoff = _cutoff(30)
        ref_weights, ref_samples = self._reference(frames, cutoff)
        coord = TestcellCoordinator(":memory:", default_calibration=CAL)
        try:
            coord.open_round("r1", expected_stations=())
            coord.ingest_round_chunk("r1", frames[:12], chunk_key="c0", window_cutoff_ms=cutoff)
            # Same samples re-uploaded under a different split and new keys.
            rep1 = coord.ingest_round_chunk("r1", frames[6:18], chunk_key="x0", window_cutoff_ms=cutoff)
            self.assertEqual(rep1.accepted_samples, 6)
            self.assertEqual(rep1.duplicate_samples, 6)
            rep2 = coord.ingest_round_chunk("r1", frames[18:], chunk_key="x1", window_cutoff_ms=cutoff)
            self.assertEqual(rep2.duplicate_samples, 0)
            # Replays of already-covered samples contribute nothing new.
            rep3 = coord.ingest_round_chunk("r1", frames[:30], chunk_key="x2", window_cutoff_ms=cutoff)
            self.assertEqual(rep3.accepted_samples, 0)
            self.assertEqual(rep3.duplicate_samples, 30)
            pub = coord.publish_round("r1")
            self.assertEqual(pub.weights, ref_weights)
            self.assertEqual(coord.snapshot().total_samples, ref_samples)
        finally:
            coord.close()

    def test_interrupted_round_resumes_across_restarts(self) -> None:
        frames = _frames(self.gen, 36, seed=515, base_ts_ms=3000, start_seq=700)
        cutoff = _cutoff(36, base_ts_ms=3000)
        ref_weights, ref_samples = self._reference(frames, cutoff)
        stations = tuple(sorted({f.station_id for f in frames}))
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "round.sqlite3"
            leg_a = TestcellCoordinator(db_path, default_calibration=CAL)
            leg_a.open_round("rr", expected_stations=stations)
            leg_a.ingest_round_chunk("rr", frames[:10], chunk_key="c0", window_cutoff_ms=cutoff)
            leg_a.ingest_round_chunk("rr", frames[10:22], chunk_key="c1", window_cutoff_ms=cutoff)
            leg_a.close()

            leg_b = TestcellCoordinator(db_path, default_calibration=CAL)
            try:
                resumed = leg_b.open_round("rr", expected_stations=stations)
                self.assertEqual(resumed.status, "open")
                self.assertEqual(resumed.chunks_committed, 2)
                retry = leg_b.ingest_round_chunk("rr", frames[10:22], chunk_key="c1", window_cutoff_ms=cutoff)
                self.assertTrue(retry.deduplicated)
                leg_b.ingest_round_chunk("rr", frames[22:29], chunk_key="n0", window_cutoff_ms=cutoff)
                leg_b.ingest_round_chunk("rr", frames[29:], chunk_key="n1", window_cutoff_ms=cutoff)
                pub = leg_b.publish_round("rr")
                self.assertEqual(pub.weights, ref_weights)
                self.assertEqual(leg_b.snapshot().total_samples, ref_samples)
            finally:
                leg_b.close()

    def test_concurrent_chunks_and_retries_never_double_or_miss(self) -> None:
        frames = _frames(self.gen, 60, seed=616)
        cutoff = _cutoff(60)
        ref_weights, ref_samples = self._reference(frames, cutoff)
        coord = TestcellCoordinator(":memory:", default_calibration=CAL)
        try:
            coord.open_round("conc", expected_stations=())
            shuffled = list(frames)
            random.Random(3).shuffle(shuffled)
            chunks = [shuffled[i : i + 6] for i in range(0, 60, 6)]
            errors: list[str] = []

            def upload(key: str, chunk) -> None:
                try:
                    coord.ingest_round_chunk("conc", chunk, chunk_key=key, window_cutoff_ms=cutoff, batch_size=2)
                except Exception as exc:  # pragma: no cover - failure captured for assertion
                    errors.append(f"{key}: {exc!r}")

            threads = []
            for idx, chunk in enumerate(chunks):
                threads.append(threading.Thread(target=upload, args=(f"k{idx}", chunk)))
                threads.append(threading.Thread(target=upload, args=(f"k{idx}", chunk)))
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            self.assertEqual(errors, [])
            status = coord.round_status("conc")
            self.assertEqual(status.chunks_committed, len(chunks))
            pub = coord.publish_round("conc")
            self.assertEqual(pub.weights, ref_weights)
            self.assertEqual(coord.snapshot().total_samples, ref_samples)
        finally:
            coord.close()


class TestRoundAdjudication(unittest.TestCase):
    def setUp(self) -> None:
        self.coord = TestcellCoordinator(":memory:", default_calibration=CAL)

    def tearDown(self) -> None:
        self.coord.close()

    def test_mid_round_status_and_station_gating(self) -> None:
        frames = _frames(self.coord, 32, seed=717)
        cutoff = _cutoff(32)
        stations = tuple(sorted({f.station_id for f in frames}))
        opened = self.coord.open_round("g1", expected_stations=stations)
        self.assertFalse(opened.publishable)
        self.assertIn("stations_missing:ST-01,ST-02,ST-03,ST-04,ST-05,ST-06,ST-07,ST-08", opened.publish_block_reasons)

        self.coord.ingest_round_chunk("g1", frames[:6], chunk_key="c0", window_cutoff_ms=cutoff)
        mid = self.coord.round_status("g1")
        self.assertFalse(mid.publishable)
        self.assertTrue(any(r.startswith("stations_missing:") for r in mid.publish_block_reasons))
        self.assertTrue(mid.flutter["provisional"])
        self.assertNotEqual(mid.provisional_weights, mid.base_weights)

        with self.assertRaises(RoundPublishError) as ctx:
            self.coord.publish_round("g1")
        self.assertTrue(any(r.startswith("stations_missing:") for r in ctx.exception.reasons))

        self.coord.ingest_round_chunk("g1", frames[6:], chunk_key="c1", window_cutoff_ms=cutoff)
        done = self.coord.round_status("g1")
        self.assertTrue(done.publishable)
        self.assertEqual(done.missing_stations, ())
        pub = self.coord.publish_round("g1")
        self.assertEqual(pub.weights, done.provisional_weights)

    def test_publish_is_atomic_with_ledger_and_idempotent(self) -> None:
        frames = _frames(self.coord, 26, seed=818)
        cutoff = _cutoff(26)
        self.coord.open_round("p1", expected_stations=())
        self.coord.ingest_round_chunk("p1", frames, chunk_key="only", window_cutoff_ms=cutoff)
        pub = self.coord.publish_round("p1")
        snap = self.coord.snapshot()
        self.assertEqual(snap.weights, pub.weights)
        self.assertEqual(snap.total_samples, pub.sample_count)
        self.assertEqual(snap.lock_rev, pub.lock_rev)
        again = self.coord.publish_round("p1")
        self.assertTrue(again.deduplicated)
        self.assertEqual(again.weights, pub.weights)
        self.assertEqual(self.coord.snapshot().lock_rev, pub.lock_rev)
        status = self.coord.round_status("p1")
        self.assertEqual(status.status, "published")
        self.assertEqual(status.published_weights, pub.weights)

    def test_stale_calibration_blocks_publish(self) -> None:
        frames = _frames(self.coord, 16, seed=919)
        cutoff = _cutoff(16)
        self.coord.open_round("s1", expected_stations=())
        self.coord.ingest_round_chunk("s1", frames, chunk_key="c0", window_cutoff_ms=cutoff)
        cal2 = CalibrationVersion(version_id="cal-v2.0", nominal_clearance_um=1410.0)
        self.coord.activate_calibration(cal2, expected_lock_rev=self.coord.snapshot().lock_rev)
        status = self.coord.round_status("s1")
        self.assertFalse(status.publishable)
        self.assertIn("stale_calibration", status.publish_block_reasons)
        with self.assertRaises(StaleVersionGateError):
            self.coord.publish_round("s1")

    def test_ledger_advance_between_open_and_publish_blocks(self) -> None:
        frames = _frames(self.coord, 16, seed=920)
        extra = _frames(self.coord, 8, seed=921, base_ts_ms=9000, start_seq=3000)
        cutoff = _cutoff(16)
        self.coord.open_round("l1", expected_stations=())
        self.coord.ingest_round_chunk("l1", frames, chunk_key="c0", window_cutoff_ms=cutoff)
        self.coord.ingest_and_update(extra, "interleaved", window_cutoff_ms=cutoff + 10_000)
        status = self.coord.round_status("l1")
        self.assertFalse(status.publishable)
        self.assertIn("ledger_advanced", status.publish_block_reasons)
        with self.assertRaises(RoundPublishError) as ctx:
            self.coord.publish_round("l1")
        self.assertIn("ledger_advanced", ctx.exception.reasons)

    def test_conflicting_sample_payload_rejected(self) -> None:
        frames = _frames(self.coord, 8, seed=1024)
        cutoff = _cutoff(8)
        self.coord.open_round("c1", expected_stations=())
        self.coord.ingest_round_chunk("c1", frames[:4], chunk_key="k0", window_cutoff_ms=cutoff)
        mutated = list(frames[4:]) + [
            StationFrame(
                sample_id=frames[0].sample_id,
                frame_seq=frames[0].frame_seq,
                station_id=frames[0].station_id,
                blade_index=frames[0].blade_index,
                rpm=frames[0].rpm,
                capture_ts_ms=frames[0].capture_ts_ms,
                tip_clearance_um=frames[0].tip_clearance_um + 5.0,
                vib_amp_um=frames[0].vib_amp_um,
                harmonic_db=frames[0].harmonic_db,
                flutter_label=frames[0].flutter_label,
            )
        ]
        with self.assertRaises(IdempotencyConflictError):
            self.coord.ingest_round_chunk("c1", mutated, chunk_key="k1", window_cutoff_ms=cutoff)

    def test_abort_round_blocks_chunks_and_publish(self) -> None:
        frames = _frames(self.coord, 10, seed=112)
        cutoff = _cutoff(10)
        self.coord.open_round("a1", expected_stations=())
        self.coord.ingest_round_chunk("a1", frames[:4], chunk_key="k0", window_cutoff_ms=cutoff)
        aborted = self.coord.abort_round("a1")
        self.assertEqual(aborted.status, "aborted")
        with self.assertRaises(RoundStateError):
            self.coord.ingest_round_chunk("a1", frames[4:], chunk_key="k1", window_cutoff_ms=cutoff)
        with self.assertRaises(RoundStateError):
            self.coord.publish_round("a1")
        with self.assertRaises(RoundNotFoundError):
            self.coord.round_status("missing-round")

    def test_reopen_with_mismatched_expectations_conflicts(self) -> None:
        self.coord.open_round("r-conf", expected_stations=("ST-01", "ST-02"))
        reopened = self.coord.open_round("r-conf", expected_stations=("ST-01", "ST-02"))
        self.assertEqual(reopened.status, "open")
        with self.assertRaises(IdempotencyConflictError):
            self.coord.open_round("r-conf", expected_stations=("ST-01", "ST-03"))

    def test_retracted_frame_blocks_publish(self) -> None:
        frames = _frames(self.coord, 20, seed=1213, start_seq=400)
        cutoff = _cutoff(20)
        self.coord.open_round("q1", expected_stations=())
        self.coord.ingest_round_chunk("q1", frames, chunk_key="k0", window_cutoff_ms=cutoff)
        frame_seq = frames[0].frame_seq
        self.coord.retract_late_frame(frame_seq, "late_drift", expected_lock_rev=self.coord.snapshot().lock_rev)
        with self.assertRaises(RoundPublishError):
            self.coord.publish_round("q1")
        self.assertGreater(self.coord.snapshot().quarantined_count, 0)


class TestRoundBenchBaseline(unittest.TestCase):
    def test_round_bench_time_and_memory_within_baseline(self) -> None:
        coord = TestcellCoordinator(":memory:", default_calibration=CAL)
        try:
            baseline = coord.run_bench(items=800, batch_size=32)
            round_bench = coord.run_round_bench(items=800, chunk_size=64, batch_size=32)
            self.assertLessEqual(
                round_bench["peak_memory_kb"],
                baseline.peak_memory_kb,
                "round path peak memory must not exceed the full-batch baseline",
            )
            self.assertLessEqual(
                round_bench["elapsed_ms"],
                max(baseline.elapsed_ms * 2.0, baseline.elapsed_ms + 300.0),
                "round path elapsed time must stay within the baseline envelope",
            )
            self.assertGreater(round_bench["throughput_items_per_sec"], 0.0)
        finally:
            coord.close()


class TestRoundHttpApi(unittest.TestCase):
    def setUp(self) -> None:
        self.coord = TestcellCoordinator(":memory:", default_calibration=CAL)
        self.router = TipVibRouter(self.coord)

    def tearDown(self) -> None:
        self.coord.close()

    def _frame_payloads(self, count: int, seed: int) -> list[dict]:
        frames = _frames(self.coord, count, seed=seed)
        return [
            {
                "sample_id": f.sample_id,
                "frame_seq": f.frame_seq,
                "station_id": f.station_id,
                "blade_index": f.blade_index,
                "rpm": f.rpm,
                "capture_ts_ms": f.capture_ts_ms,
                "tip_clearance_um": f.tip_clearance_um,
                "vib_amp_um": f.vib_amp_um,
                "harmonic_db": f.harmonic_db,
                "flutter_label": f.flutter_label,
                "probe_online": f.probe_online,
                "is_padding": f.is_padding,
            }
            for f in frames
        ]

    def test_round_lifecycle_over_http(self) -> None:
        payloads = self._frame_payloads(16, seed=2024)
        cutoff = _cutoff(16)
        st_open, opened = self.router.dispatch(
            "POST", "/api/v1/rounds/open", {"round_id": "http-r1", "expected_stations": []}
        )
        self.assertEqual(st_open, 200)
        self.assertEqual(opened["status"], "open")

        st_ck, chunk = self.router.dispatch(
            "POST",
            "/api/v1/rounds/chunk",
            {
                "round_id": "http-r1",
                "chunk_key": "ck-0",
                "window_cutoff_ms": cutoff,
                "frames": payloads,
            },
        )
        self.assertEqual(st_ck, 200)
        self.assertEqual(chunk["accepted_samples"], 16)

        st_dup, dup = self.router.dispatch(
            "POST",
            "/api/v1/rounds/chunk",
            {
                "round_id": "http-r1",
                "chunk_key": "ck-0",
                "window_cutoff_ms": cutoff,
                "frames": payloads,
            },
        )
        self.assertEqual(st_dup, 200)
        self.assertTrue(dup["deduplicated"])

        st_st, status = self.router.dispatch("GET", "/api/v1/rounds/status?round_id=http-r1")
        self.assertEqual(st_st, 200)
        self.assertTrue(status["publishable"])

        st_pub, published = self.router.dispatch("POST", "/api/v1/rounds/publish", {"round_id": "http-r1"})
        self.assertEqual(st_pub, 200)
        self.assertEqual(published["weights"], status["provisional_weights"])

        st_again, again = self.router.dispatch("POST", "/api/v1/rounds/publish", {"round_id": "http-r1"})
        self.assertEqual(st_again, 200)
        self.assertTrue(again["deduplicated"])

    def test_round_http_error_codes(self) -> None:
        st_404, err = self.router.dispatch("GET", "/api/v1/rounds/status?round_id=nope")
        self.assertEqual(st_404, 404)
        self.assertEqual(err["error"], "round_not_found")

        st_400, _ = self.router.dispatch("GET", "/api/v1/rounds/status")
        self.assertEqual(st_400, 400)

        st_404b, _ = self.router.dispatch(
            "POST",
            "/api/v1/rounds/chunk",
            {"round_id": "ghost", "chunk_key": "c", "window_cutoff_ms": 10, "frames": []},
        )
        self.assertEqual(st_404b, 404)

        payloads = self._frame_payloads(8, seed=99)
        self.router.dispatch(
            "POST", "/api/v1/rounds/open", {"round_id": "gate-r", "expected_stations": ["ST-01", "ST-99"]}
        )
        self.router.dispatch(
            "POST",
            "/api/v1/rounds/chunk",
            {"round_id": "gate-r", "chunk_key": "c0", "window_cutoff_ms": _cutoff(8), "frames": payloads},
        )
        st_422, blocked = self.router.dispatch("POST", "/api/v1/rounds/publish", {"round_id": "gate-r"})
        self.assertEqual(st_422, 422)
        self.assertEqual(blocked["error"], "round_not_publishable")
        self.assertIn("stations_missing:ST-99", blocked["reasons"])


if __name__ == "__main__":
    unittest.main()
