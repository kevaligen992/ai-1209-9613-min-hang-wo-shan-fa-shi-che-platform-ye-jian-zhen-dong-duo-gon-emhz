from __future__ import annotations

import json
import sqlite3
import time
from decimal import Decimal
from pathlib import Path

from turbofan_tip_vib.hangar_wal_store.contracts import (
    BatchCommitRecord,
    CalibrationNotFoundError,
    CalibrationVersion,
    CommitOutcome,
    IdempotencyConflictError,
    LedgerSnapshot,
    OptimisticLockError,
    QuarantineRecord,
    RetractionOutcome,
    RollbackOutcome,
)

INITIAL_WEIGHTS = (0.0, 0.0, 0.0, 0.0)


class HangarWalStore:
    """SQLite WAL ledger for test-cell calibration versions, batch commits, and retractions."""

    def __init__(self, db_path: str | Path = ":memory:", default_calibration: CalibrationVersion | None = None) -> None:
        self._db_path = str(db_path)
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._db_path, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._configure_wal()
        self._init_schema()
        base_cal = default_calibration or CalibrationVersion(version_id="cal-v1.0")
        self._ensure_seeded(base_cal)

    def _configure_wal(self) -> None:
        if self._db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.execute("PRAGMA busy_timeout=3000")

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS calibration_versions (
                version_id TEXT PRIMARY KEY,
                config_digest TEXT NOT NULL,
                params_json TEXT NOT NULL,
                is_active INTEGER NOT NULL DEFAULT 0,
                created_ms INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS ledger_state (
                singleton_id INTEGER PRIMARY KEY CHECK (singleton_id = 1),
                active_version TEXT NOT NULL,
                active_digest TEXT NOT NULL,
                lock_rev INTEGER NOT NULL,
                weights_json TEXT NOT NULL,
                total_samples INTEGER NOT NULL,
                updated_ms INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS batch_commits (
                commit_seq INTEGER PRIMARY KEY AUTOINCREMENT,
                idempotency_key TEXT NOT NULL UNIQUE,
                version_id TEXT NOT NULL,
                config_digest TEXT NOT NULL,
                frame_seqs_json TEXT NOT NULL,
                sample_count INTEGER NOT NULL,
                weight_delta_json TEXT NOT NULL,
                payload_digest TEXT NOT NULL,
                retracted INTEGER NOT NULL DEFAULT 0,
                created_ms INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS retracted_frames (
                frame_seq INTEGER PRIMARY KEY,
                reason TEXT NOT NULL,
                lock_rev INTEGER NOT NULL,
                retracted_ms INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS quarantine_events (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                frame_seq INTEGER NOT NULL,
                version_id TEXT NOT NULL,
                reason TEXT NOT NULL,
                detail_json TEXT NOT NULL,
                created_ms INTEGER NOT NULL
            );
            """
        )

    def _ensure_seeded(self, base_cal: CalibrationVersion) -> None:
        row = self._conn.execute("SELECT COUNT(*) AS cnt FROM ledger_state").fetchone()
        if row and row["cnt"] > 0:
            return
        now_ms = int(time.time() * 1000)
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            row = self._conn.execute("SELECT COUNT(*) AS cnt FROM ledger_state").fetchone()
            if row and row["cnt"] == 0:
                self._conn.execute(
                    "INSERT OR IGNORE INTO calibration_versions (version_id, config_digest, params_json, is_active, created_ms) "
                    "VALUES (?, ?, ?, 1, ?)",
                    (base_cal.version_id, base_cal.config_digest, base_cal.to_json(), now_ms),
                )
                self._conn.execute(
                    "INSERT INTO ledger_state (singleton_id, active_version, active_digest, lock_rev, weights_json, total_samples, updated_ms) "
                    "VALUES (1, ?, ?, 1, ?, 0, ?)",
                    (base_cal.version_id, base_cal.config_digest, json.dumps(list(INITIAL_WEIGHTS)), now_ms),
                )
            self._conn.execute("COMMIT")
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def close(self) -> None:
        self._conn.close()

    def register_calibration(
        self,
        calibration: CalibrationVersion,
        activate: bool = True,
        expected_lock_rev: int | None = None,
    ) -> int:
        now_ms = int(time.time() * 1000)
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            state = self._conn.execute("SELECT * FROM ledger_state WHERE singleton_id = 1").fetchone()
            cur_rev = int(state["lock_rev"])
            if expected_lock_rev is not None and cur_rev != expected_lock_rev:
                raise OptimisticLockError(
                    f"lock_rev mismatch: expected {expected_lock_rev}, actual {cur_rev}"
                )
            if activate:
                self._conn.execute("UPDATE calibration_versions SET is_active = 0")
            self._conn.execute(
                "INSERT INTO calibration_versions (version_id, config_digest, params_json, is_active, created_ms) "
                "VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(version_id) DO UPDATE SET config_digest=excluded.config_digest, "
                "params_json=excluded.params_json, is_active=excluded.is_active",
                (calibration.version_id, calibration.config_digest, calibration.to_json(), 1 if activate else 0, now_ms),
            )
            new_rev = cur_rev
            if activate:
                new_rev = cur_rev + 1
                weights, total_samples = self._recompute_active_totals(calibration.version_id, calibration.config_digest)
                self._conn.execute(
                    "UPDATE ledger_state SET active_version = ?, active_digest = ?, lock_rev = ?, "
                    "weights_json = ?, total_samples = ?, updated_ms = ? WHERE singleton_id = 1",
                    (
                        calibration.version_id,
                        calibration.config_digest,
                        new_rev,
                        json.dumps(list(weights)),
                        total_samples,
                        now_ms,
                    ),
                )
            self._conn.execute("COMMIT")
            return new_rev
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def get_active_calibration(self) -> CalibrationVersion:
        row = self._conn.execute(
            "SELECT params_json FROM calibration_versions WHERE is_active = 1 ORDER BY created_ms DESC LIMIT 1"
        ).fetchone()
        if not row:
            raise CalibrationNotFoundError("no active calibration version")
        return CalibrationVersion.from_json(row["params_json"])

    def list_calibrations(self) -> list[dict[str, object]]:
        rows = self._conn.execute(
            "SELECT version_id, config_digest, is_active, created_ms FROM calibration_versions ORDER BY created_ms ASC"
        ).fetchall()
        return [
            {
                "version_id": r["version_id"],
                "config_digest": r["config_digest"],
                "is_active": bool(r["is_active"]),
                "created_ms": int(r["created_ms"]),
            }
            for r in rows
        ]

    def get_ledger_snapshot(self) -> LedgerSnapshot:
        state = self._conn.execute("SELECT * FROM ledger_state WHERE singleton_id = 1").fetchone()
        ret_cnt = self._conn.execute("SELECT COUNT(*) AS cnt FROM retracted_frames").fetchone()["cnt"]
        q_cnt = self._conn.execute("SELECT COUNT(*) AS cnt FROM quarantine_events").fetchone()["cnt"]
        raw_w = json.loads(state["weights_json"])
        return LedgerSnapshot(
            active_version=state["active_version"],
            active_digest=state["active_digest"],
            lock_rev=int(state["lock_rev"]),
            weights=(float(raw_w[0]), float(raw_w[1]), float(raw_w[2]), float(raw_w[3])),
            total_samples=int(state["total_samples"]),
            retracted_frame_count=int(ret_cnt),
            quarantined_count=int(q_cnt),
        )

    def _recompute_active_totals(
        self, version_id: str, config_digest: str
    ) -> tuple[tuple[float, float, float, float], int]:
        rows = self._conn.execute(
            "SELECT sample_count, weight_delta_json FROM batch_commits "
            "WHERE retracted = 0 AND version_id = ? AND config_digest = ? ORDER BY commit_seq ASC",
            (version_id, config_digest),
        ).fetchall()
        acc = [Decimal("0"), Decimal("0"), Decimal("0"), Decimal("0")]
        total_samples = 0
        for row in rows:
            total_samples += int(row["sample_count"])
            deltas = json.loads(row["weight_delta_json"])
            for idx in range(4):
                acc[idx] += Decimal(str(deltas[idx]))
        return (float(acc[0]), float(acc[1]), float(acc[2]), float(acc[3])), total_samples

    def commit_batch(self, record: BatchCommitRecord, expected_lock_rev: int) -> CommitOutcome:
        now_ms = int(time.time() * 1000)
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            existing = self._conn.execute(
                "SELECT * FROM batch_commits WHERE idempotency_key = ?", (record.idempotency_key,)
            ).fetchone()
            state = self._conn.execute("SELECT * FROM ledger_state WHERE singleton_id = 1").fetchone()
            if existing:
                if existing["payload_digest"] != record.payload_digest or existing["config_digest"] != record.config_digest:
                    raise IdempotencyConflictError(
                        f"idempotency_key {record.idempotency_key} already committed with different payload"
                    )
                cur_w = json.loads(state["weights_json"])
                self._conn.execute("COMMIT")
                return CommitOutcome(
                    idempotency_key=record.idempotency_key,
                    deduplicated=True,
                    lock_rev=int(state["lock_rev"]),
                    active_version=state["active_version"],
                    weights=(float(cur_w[0]), float(cur_w[1]), float(cur_w[2]), float(cur_w[3])),
                    total_samples=int(state["total_samples"]),
                )

            cur_rev = int(state["lock_rev"])
            if cur_rev != expected_lock_rev:
                raise OptimisticLockError(
                    f"lock_rev mismatch: expected {expected_lock_rev}, actual {cur_rev}"
                )
            if state["active_version"] != record.version_id or state["active_digest"] != record.config_digest:
                raise OptimisticLockError(
                    f"stale calibration {record.version_id}; active is {state['active_version']}"
                )

            retracted_rows = self._conn.execute("SELECT frame_seq FROM retracted_frames").fetchall()
            retracted_set = {int(r["frame_seq"]) for r in retracted_rows}
            if any(seq in retracted_set for seq in record.frame_seqs):
                raise OptimisticLockError("batch references already-retracted frame_seq")

            self._conn.execute(
                "INSERT INTO batch_commits (idempotency_key, version_id, config_digest, frame_seqs_json, "
                "sample_count, weight_delta_json, payload_digest, retracted, created_ms) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?)",
                (
                    record.idempotency_key,
                    record.version_id,
                    record.config_digest,
                    json.dumps(list(record.frame_seqs)),
                    record.sample_count,
                    json.dumps(list(record.weight_delta)),
                    record.payload_digest,
                    now_ms,
                ),
            )
            weights, total_samples = self._recompute_active_totals(record.version_id, record.config_digest)
            new_rev = cur_rev + 1
            self._conn.execute(
                "UPDATE ledger_state SET lock_rev = ?, weights_json = ?, total_samples = ?, updated_ms = ? "
                "WHERE singleton_id = 1",
                (new_rev, json.dumps(list(weights)), total_samples, now_ms),
            )
            self._conn.execute("COMMIT")
            return CommitOutcome(
                idempotency_key=record.idempotency_key,
                deduplicated=False,
                lock_rev=new_rev,
                active_version=state["active_version"],
                weights=weights,
                total_samples=total_samples,
            )
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def retract_late_frame(self, frame_seq: int, reason: str, expected_lock_rev: int) -> RetractionOutcome:
        now_ms = int(time.time() * 1000)
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            state = self._conn.execute("SELECT * FROM ledger_state WHERE singleton_id = 1").fetchone()
            cur_rev = int(state["lock_rev"])
            if cur_rev != expected_lock_rev:
                raise OptimisticLockError(
                    f"lock_rev mismatch: expected {expected_lock_rev}, actual {cur_rev}"
                )
            rows = self._conn.execute(
                "SELECT commit_seq, frame_seqs_json FROM batch_commits WHERE retracted = 0"
            ).fetchall()
            retracted_count = 0
            for row in rows:
                seqs = json.loads(row["frame_seqs_json"])
                if frame_seq in seqs:
                    self._conn.execute(
                        "UPDATE batch_commits SET retracted = 1 WHERE commit_seq = ?", (row["commit_seq"],)
                    )
                    retracted_count += 1
            new_rev = cur_rev + 1
            self._conn.execute(
                "INSERT OR REPLACE INTO retracted_frames (frame_seq, reason, lock_rev, retracted_ms) "
                "VALUES (?, ?, ?, ?)",
                (frame_seq, reason, new_rev, now_ms),
            )
            weights, total_samples = self._recompute_active_totals(state["active_version"], state["active_digest"])
            self._conn.execute(
                "UPDATE ledger_state SET lock_rev = ?, weights_json = ?, total_samples = ?, updated_ms = ? "
                "WHERE singleton_id = 1",
                (new_rev, json.dumps(list(weights)), total_samples, now_ms),
            )
            self._conn.execute("COMMIT")
            return RetractionOutcome(
                frame_seq=frame_seq,
                retracted_commits=retracted_count,
                lock_rev=new_rev,
                active_version=state["active_version"],
                weights=weights,
                total_samples=total_samples,
            )
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def rollback_calibration(self, target_version: str, expected_lock_rev: int) -> RollbackOutcome:
        now_ms = int(time.time() * 1000)
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            state = self._conn.execute("SELECT * FROM ledger_state WHERE singleton_id = 1").fetchone()
            cur_rev = int(state["lock_rev"])
            if cur_rev != expected_lock_rev:
                raise OptimisticLockError(
                    f"lock_rev mismatch: expected {expected_lock_rev}, actual {cur_rev}"
                )
            target_row = self._conn.execute(
                "SELECT * FROM calibration_versions WHERE version_id = ?", (target_version,)
            ).fetchone()
            if not target_row:
                raise CalibrationNotFoundError(f"calibration version {target_version} not found")
            prev_version = state["active_version"]
            target_digest = target_row["config_digest"]

            isolated = self._conn.execute(
                "SELECT COUNT(*) AS cnt FROM batch_commits WHERE retracted = 0 AND version_id != ?",
                (target_version,),
            ).fetchone()["cnt"]
            self._conn.execute("UPDATE calibration_versions SET is_active = 0")
            self._conn.execute("UPDATE calibration_versions SET is_active = 1 WHERE version_id = ?", (target_version,))

            weights, total_samples = self._recompute_active_totals(target_version, target_digest)
            new_rev = cur_rev + 1
            self._conn.execute(
                "UPDATE ledger_state SET active_version = ?, active_digest = ?, lock_rev = ?, "
                "weights_json = ?, total_samples = ?, updated_ms = ? WHERE singleton_id = 1",
                (target_version, target_digest, new_rev, json.dumps(list(weights)), total_samples, now_ms),
            )
            self._conn.execute("COMMIT")
            return RollbackOutcome(
                previous_version=prev_version,
                active_version=target_version,
                active_digest=target_digest,
                lock_rev=new_rev,
                isolated_commits=int(isolated),
                weights=weights,
                total_samples=total_samples,
            )
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def is_frame_retracted(self, frame_seq: int) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM retracted_frames WHERE frame_seq = ?", (frame_seq,)
        ).fetchone()
        return row is not None

    def record_quarantine(self, event: QuarantineRecord) -> None:
        now_ms = int(time.time() * 1000)
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            self._conn.execute(
                "INSERT INTO quarantine_events (frame_seq, version_id, reason, detail_json, created_ms) "
                "VALUES (?, ?, ?, ?, ?)",
                (event.frame_seq, event.version_id, event.reason, json.dumps(event.detail, sort_keys=True), now_ms),
            )
            self._conn.execute("COMMIT")
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def list_quarantines(self) -> list[QuarantineRecord]:
        rows = self._conn.execute(
            "SELECT frame_seq, version_id, reason, detail_json FROM quarantine_events ORDER BY event_id ASC"
        ).fetchall()
        return [
            QuarantineRecord(
                frame_seq=int(r["frame_seq"]),
                version_id=r["version_id"],
                reason=r["reason"],
                detail=json.loads(r["detail_json"]),
            )
            for r in rows
        ]
