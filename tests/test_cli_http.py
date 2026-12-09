from __future__ import annotations

import io
import json
import threading
import unittest
import urllib.error
import urllib.request
from contextlib import redirect_stdout

from turbofan_tip_vib.cli import run_cli
from turbofan_tip_vib.coordinator import TestcellCoordinator
from turbofan_tip_vib.hangar_wal_store import CalibrationVersion
from turbofan_tip_vib.http_api import TipVibRouter, create_server


class TestCliAndHttpApi(unittest.TestCase):
    def setUp(self) -> None:
        self.coord = TestcellCoordinator(":memory:")
        self.router = TipVibRouter(self.coord)

    def tearDown(self) -> None:
        self.coord.close()

    def test_router_healthz_and_routes_and_404(self) -> None:
        st, health = self.router.dispatch("GET", "/healthz")
        self.assertEqual(st, 200)
        self.assertEqual(health["status"], "ok")

        st_r, routes = self.router.dispatch("GET", "/routes")
        self.assertEqual(st_r, 200)
        self.assertGreaterEqual(len(routes["routes"]), 5)

        st_404, err = self.router.dispatch("GET", "/unknown/endpoint")
        self.assertEqual(st_404, 404)
        self.assertEqual(err["error"], "not_found")

    def test_router_ingest_retract_and_rollback_lifecycle(self) -> None:
        frames = [
            {
                "sample_id": "s1",
                "frame_seq": 500,
                "station_id": "ST-01",
                "blade_index": 0,
                "rpm": 8400.0,
                "capture_ts_ms": 1000,
                "tip_clearance_um": 1435.0,
                "vib_amp_um": 45.0,
                "harmonic_db": 71.0,
                "flutter_label": 0.4,
            },
            {
                "sample_id": "s2",
                "frame_seq": 500,
                "station_id": "ST-02",
                "blade_index": 1,
                "rpm": 8400.0,
                "capture_ts_ms": 1000,
                "tip_clearance_um": 1465.0,
                "vib_amp_um": 39.0,
                "harmonic_db": 65.0,
                "flutter_label": 0.2,
            },
        ]
        st_ing, rep = self.router.dispatch(
            "POST",
            "/api/v1/testcell/ingest",
            {
                "idempotency_key": "http-k1",
                "window_cutoff_ms": 2000,
                "batch_size": 1,
                "frames": frames,
            },
        )
        self.assertEqual(st_ing, 200)
        self.assertTrue(rep["admitted"])
        self.assertEqual(rep["active_frames"], 2)

        cal2 = CalibrationVersion(version_id="cal-v2.0", nominal_clearance_um=1410.0)
        rev2 = self.coord.activate_calibration(cal2, expected_lock_rev=rep["lock_rev"])
        st_ret, ret_out = self.router.dispatch(
            "POST",
            "/api/v1/frames/retract",
            {"frame_seq": 500, "reason": "sensor_drift", "expected_lock_rev": rev2},
        )
        self.assertEqual(st_ret, 200)
        self.assertEqual(ret_out["retracted_commits"], 1)

        st_rb, rb_out = self.router.dispatch(
            "POST",
            "/api/v1/calibrations/rollback",
            {"target_version": "cal-v1.0", "expected_lock_rev": ret_out["lock_rev"]},
        )
        self.assertEqual(st_rb, 200)
        self.assertEqual(rb_out["active_version"], "cal-v1.0")
        self.assertEqual(rb_out["total_samples"], 0)

    def test_router_conflict_and_bad_request_responses(self) -> None:
        st_bad, _ = self.router.dispatch("POST", "/api/v1/testcell/ingest", {"frames": "not-list"})
        self.assertEqual(st_bad, 400)

        st_conf, err = self.router.dispatch(
            "POST",
            "/api/v1/calibrations/rollback",
            {"target_version": "cal-v1.0", "expected_lock_rev": 999},
        )
        self.assertEqual(st_conf, 409)
        self.assertEqual(err["error"], "optimistic_lock_conflict")

    def test_cli_demo_command_outputs_valid_json(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = run_cli(["demo"])
        self.assertEqual(code, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["final_snapshot"]["active_version"], "cal-v1.0")

    def test_cli_bench_and_fault_replay_commands(self) -> None:
        buf_b = io.StringIO()
        with redirect_stdout(buf_b):
            code_b = run_cli(["bench", "--items", "96", "--batch-size", "16"])
        self.assertEqual(code_b, 0)
        bench_data = json.loads(buf_b.getvalue())
        self.assertEqual(bench_data["items"], 96)

        buf_f = io.StringIO()
        with redirect_stdout(buf_f):
            code_f = run_cli(["fault-replay"])
        self.assertEqual(code_f, 0)
        fault_data = json.loads(buf_f.getvalue())
        self.assertEqual(fault_data["status"], "ok")
        self.assertTrue(fault_data["parity"]["all_passed"])

    def test_cli_round_replay_reports_exact_parity(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = run_cli(["round-replay", "--items", "40", "--seed", "5150"])
        self.assertEqual(code, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["status"], "ok")
        self.assertTrue(data["parity"]["exact_match"])
        self.assertTrue(data["parity"]["sample_count_match"])
        self.assertTrue(data["resumed"]["retry_same_chunk_deduplicated"])
        self.assertTrue(data["republish_deduplicated"])
        self.assertFalse(data["mid_round"]["publishable"])
        self.assertGreater(len(data["mid_round"]["missing_stations"]), 0)

    def test_ephemeral_port_http_smoke(self) -> None:
        server = create_server("127.0.0.1", 0, self.coord)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2) as resp:
                self.assertEqual(resp.status, 200)
                body = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(body["status"], "ok")
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/missing-route", timeout=2)
            self.assertEqual(ctx.exception.code, 404)
            ctx.exception.close()
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
