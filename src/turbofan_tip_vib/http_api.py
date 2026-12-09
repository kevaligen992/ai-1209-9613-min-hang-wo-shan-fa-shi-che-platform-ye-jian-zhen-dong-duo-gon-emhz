from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

from turbofan_tip_vib.coordinator import TestcellCoordinator
from turbofan_tip_vib.hangar_wal_store import (
    CalibrationNotFoundError,
    IdempotencyConflictError,
    OptimisticLockError,
)
from turbofan_tip_vib.testcell_vib_feed import StationFrame

REGISTERED_ROUTES: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Liveness and active calibration summary"},
    {"method": "GET", "path": "/routes", "summary": "Registered HTTP API routes"},
    {"method": "GET", "path": "/api/v1/calibrations", "summary": "List calibration versions"},
    {"method": "POST", "path": "/api/v1/calibrations/rollback", "summary": "Rollback active calibration"},
    {"method": "POST", "path": "/api/v1/testcell/ingest", "summary": "Ingest test-cell micro-batch"},
    {"method": "POST", "path": "/api/v1/frames/retract", "summary": "Retract late or faulty frame"},
    {"method": "GET", "path": "/api/v1/ledger/summary", "summary": "Ledger weights and quarantine totals"},
)


class TipVibRouter:
    """Pure Python request dispatcher backing the ThreadingHTTPServer handler."""

    def __init__(self, coordinator: TestcellCoordinator) -> None:
        self._coord = coordinator

    def dispatch(
        self, method: str, raw_path: str, body: dict[str, Any] | None = None
    ) -> tuple[int, dict[str, Any]]:
        path = urlparse(raw_path).path
        verb = method.upper()
        payload = body or {}

        if verb == "GET" and path == "/healthz":
            snap = self._coord.snapshot()
            return HTTPStatus.OK, {
                "status": "ok",
                "service": "turbofan_tip_vib",
                "active_version": snap.active_version,
                "lock_rev": snap.lock_rev,
            }

        if verb == "GET" and path == "/routes":
            return HTTPStatus.OK, {"routes": list(REGISTERED_ROUTES)}

        if verb == "GET" and path == "/api/v1/calibrations":
            snap = self._coord.snapshot()
            return HTTPStatus.OK, {
                "active_version": snap.active_version,
                "active_digest": snap.active_digest,
                "lock_rev": snap.lock_rev,
                "versions": self._coord.list_calibrations(),
            }

        if verb == "GET" and path == "/api/v1/ledger/summary":
            snap = self._coord.snapshot()
            return HTTPStatus.OK, {
                "snapshot": snap.to_dict(),
                "quarantines": [q.to_dict() for q in self._coord.store.list_quarantines()],
            }

        if verb == "POST" and path == "/api/v1/calibrations/rollback":
            try:
                target = str(payload["target_version"])
                expected_rev = int(payload["expected_lock_rev"])
                outcome = self._coord.rollback_calibration(target, expected_rev)
                return HTTPStatus.OK, {
                    "previous_version": outcome.previous_version,
                    "active_version": outcome.active_version,
                    "active_digest": outcome.active_digest,
                    "lock_rev": outcome.lock_rev,
                    "isolated_commits": outcome.isolated_commits,
                    "weights": list(outcome.weights),
                    "total_samples": outcome.total_samples,
                }
            except (KeyError, TypeError, ValueError) as exc:
                return HTTPStatus.BAD_REQUEST, {"error": "invalid_request", "detail": str(exc)}
            except OptimisticLockError as exc:
                return HTTPStatus.CONFLICT, {"error": "optimistic_lock_conflict", "detail": str(exc)}
            except CalibrationNotFoundError as exc:
                return HTTPStatus.NOT_FOUND, {"error": "calibration_not_found", "detail": str(exc)}

        if verb == "POST" and path == "/api/v1/testcell/ingest":
            try:
                raw_frames = payload.get("frames")
                if not isinstance(raw_frames, list):
                    raise ValueError("frames must be a JSON list")
                frames = [StationFrame.from_dict(item) for item in raw_frames]
                idem_key = str(payload["idempotency_key"])
                cutoff_ms = int(payload["window_cutoff_ms"])
                batch_size = int(payload.get("batch_size", 8))
                expected_rev = (
                    int(payload["expected_lock_rev"])
                    if "expected_lock_rev" in payload and payload["expected_lock_rev"] is not None
                    else None
                )
                report = self._coord.ingest_and_update(
                    frames=frames,
                    idempotency_key=idem_key,
                    window_cutoff_ms=cutoff_ms,
                    batch_size=batch_size,
                    expected_lock_rev=expected_rev,
                )
                return HTTPStatus.OK, report.to_dict()
            except (KeyError, TypeError, ValueError) as exc:
                return HTTPStatus.BAD_REQUEST, {"error": "invalid_request", "detail": str(exc)}
            except (OptimisticLockError, IdempotencyConflictError) as exc:
                return HTTPStatus.CONFLICT, {"error": "commit_conflict", "detail": str(exc)}

        if verb == "POST" and path == "/api/v1/frames/retract":
            try:
                frame_seq = int(payload["frame_seq"])
                reason = str(payload.get("reason", "late_telemetry_retraction"))
                expected_rev = int(payload["expected_lock_rev"])
                res = self._coord.retract_late_frame(frame_seq, reason, expected_rev)
                return HTTPStatus.OK, {
                    "frame_seq": res.frame_seq,
                    "retracted_commits": res.retracted_commits,
                    "lock_rev": res.lock_rev,
                    "active_version": res.active_version,
                    "weights": list(res.weights),
                    "total_samples": res.total_samples,
                }
            except (KeyError, TypeError, ValueError) as exc:
                return HTTPStatus.BAD_REQUEST, {"error": "invalid_request", "detail": str(exc)}
            except OptimisticLockError as exc:
                return HTTPStatus.CONFLICT, {"error": "optimistic_lock_conflict", "detail": str(exc)}

        return HTTPStatus.NOT_FOUND, {"error": "not_found", "path": path, "method": verb}


def make_handler_class(router: TipVibRouter) -> type[BaseHTTPRequestHandler]:
    class TipVibRequestHandler(BaseHTTPRequestHandler):
        def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
            encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:
            status_code, payload = router.dispatch("GET", self.path, None)
            self._send_json(status_code, payload)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8")) if raw else {}
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_json", "detail": str(exc)})
                return
            if not isinstance(body, dict):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_json", "detail": "expected object"})
                return
            status_code, payload = router.dispatch("POST", self.path, body)
            self._send_json(status_code, payload)

        def log_message(self, format: str, *args: object) -> None:
            return

    return TipVibRequestHandler


def create_server(
    host: str, port: int, coordinator: TestcellCoordinator
) -> ThreadingHTTPServer:
    router = TipVibRouter(coordinator)
    handler_cls = make_handler_class(router)
    return ThreadingHTTPServer((host, port), handler_cls)
