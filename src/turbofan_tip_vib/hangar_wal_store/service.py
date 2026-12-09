from __future__ import annotations

import json
import math
import sqlite3
import threading
import time
from contextlib import contextmanager
from decimal import Decimal, localcontext
from pathlib import Path
from typing import Iterator, Sequence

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
    RoundAccumDelta,
    RoundChunkOutcome,
    RoundConcurrencyConflictError,
    RoundNotFoundError,
    RoundPublishError,
    RoundPublishOutcome,
    RoundSampleRecord,
    RoundSessionState,
    RoundStateError,
)

INITIAL_WEIGHTS = (0.0, 0.0, 0.0, 0.0)

ROUND_SUM_FIELDS: tuple[str, ...] = (
    "sum_bias",
    "sum_clearance_z",
    "sum_amp_z",
    "sum_harmonic_z",
    "sum_label",
    "sum_rpm",
    "grad_bias",
    "grad_clearance",
    "grad_amp",
    "grad_harmonic",
)

_IN_CLAUSE_PAGE = 500

# Decimal precision is pinned explicitly because the default context is thread-local;
# round sums must accumulate identically no matter which worker thread commits a chunk.
_STORE_DECIMAL_PREC = 34


@contextmanager
def _pinned_decimal_ctx() -> Iterator[None]:
    with localcontext() as ctx:
        ctx.prec = _STORE_DECIMAL_PREC
        yield


class HangarWalStore:
    """SQLite WAL ledger for calibration versions, batch commits, retractions, and round sessions."""

    def __init__(self, db_path: str | Path = ":memory:", default_calibration: CalibrationVersion | None = None) -> None:
        self._db_path = str(db_path)
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._db_path, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._write_lock = threading.RLock()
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

            CREATE TABLE IF NOT EXISTS round_sessions (
                round_id TEXT PRIMARY KEY,
                version_id TEXT NOT NULL,
                config_digest TEXT NOT NULL,
                base_weights_json TEXT NOT NULL,
                open_lock_rev INTEGER NOT NULL,
                expected_stations_json TEXT NOT NULL,
                status TEXT NOT NULL,
                active_count INTEGER NOT NULL DEFAULT 0,
                masked_count INTEGER NOT NULL DEFAULT 0,
                chunks_committed INTEGER NOT NULL DEFAULT 0,
                sum_bias TEXT NOT NULL DEFAULT '0',
                sum_clearance_z TEXT NOT NULL DEFAULT '0',
                sum_amp_z TEXT NOT NULL DEFAULT '0',
                sum_harmonic_z TEXT NOT NULL DEFAULT '0',
                sum_label TEXT NOT NULL DEFAULT '0',
                sum_rpm TEXT NOT NULL DEFAULT '0',
                grad_bias TEXT NOT NULL DEFAULT '0',
                grad_clearance TEXT NOT NULL DEFAULT '0',
                grad_amp TEXT NOT NULL DEFAULT '0',
                grad_harmonic TEXT NOT NULL DEFAULT '0',
                station_counts_json TEXT NOT NULL DEFAULT '{}',
                created_ms INTEGER NOT NULL,
                updated_ms INTEGER NOT NULL,
                published_weights_json TEXT,
                publish_delta_json TEXT,
                publish_lock_rev INTEGER,
                published_ms INTEGER
            );

            CREATE TABLE IF NOT EXISTS round_samples (
                round_id TEXT NOT NULL,
                sample_id TEXT NOT NULL,
                sample_digest TEXT NOT NULL,
                frame_seq INTEGER NOT NULL,
                station_id TEXT NOT NULL,
                active INTEGER NOT NULL,
                created_ms INTEGER NOT NULL,
                PRIMARY KEY (round_id, sample_id)
            );

            CREATE TABLE IF NOT EXISTS round_chunks (
                round_id TEXT NOT NULL,
                chunk_key TEXT NOT NULL,
                payload_digest TEXT NOT NULL,
                accepted_count INTEGER NOT NULL,
                duplicate_count INTEGER NOT NULL,
                created_ms INTEGER NOT NULL,
                PRIMARY KEY (round_id, chunk_key)
            );
            """
        )

    @contextmanager
    def _write_txn(self) -> Iterator[None]:
        """Serialize writers on the shared connection and wrap work in BEGIN IMMEDIATE."""
        with self._write_lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
            else:
                self._conn.execute("COMMIT")

    def _ensure_seeded(self, base_cal: CalibrationVersion) -> None:
        row = self._conn.execute("SELECT COUNT(*) AS cnt FROM ledger_state").fetchone()
        if row and row["cnt"] > 0:
            return
        now_ms = int(time.time() * 1000)
        with self._write_txn():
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

    def close(self) -> None:
        self._conn.close()

    def register_calibration(
        self,
        calibration: CalibrationVersion,
        activate: bool = True,
        expected_lock_rev: int | None = None,
    ) -> int:
        now_ms = int(time.time() * 1000)
        with self._write_txn():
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
            return new_rev

    def get_active_calibration(self) -> CalibrationVersion:
        row = self._conn.execute(
            "SELECT params_json FROM calibration_versions WHERE is_active = 1 ORDER BY created_ms DESC LIMIT 1"
        ).fetchone()
        if not row:
            raise CalibrationNotFoundError("no active calibration version")
        return CalibrationVersion.from_json(row["params_json"])

    def get_calibration_version(self, version_id: str) -> CalibrationVersion:
        row = self._conn.execute(
            "SELECT params_json FROM calibration_versions WHERE version_id = ?", (version_id,)
        ).fetchone()
        if not row:
            raise CalibrationNotFoundError(f"calibration version {version_id} not found")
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
        with _pinned_decimal_ctx():
            for row in rows:
                total_samples += int(row["sample_count"])
                deltas = json.loads(row["weight_delta_json"])
                for idx in range(4):
                    acc[idx] += Decimal(str(deltas[idx]))
        return (float(acc[0]), float(acc[1]), float(acc[2]), float(acc[3])), total_samples

    def commit_batch(self, record: BatchCommitRecord, expected_lock_rev: int) -> CommitOutcome:
        now_ms = int(time.time() * 1000)
        with self._write_txn():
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
            return CommitOutcome(
                idempotency_key=record.idempotency_key,
                deduplicated=False,
                lock_rev=new_rev,
                active_version=state["active_version"],
                weights=weights,
                total_samples=total_samples,
            )

    def retract_late_frame(self, frame_seq: int, reason: str, expected_lock_rev: int) -> RetractionOutcome:
        now_ms = int(time.time() * 1000)
        with self._write_txn():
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
            return RetractionOutcome(
                frame_seq=frame_seq,
                retracted_commits=retracted_count,
                lock_rev=new_rev,
                active_version=state["active_version"],
                weights=weights,
                total_samples=total_samples,
            )

    def rollback_calibration(self, target_version: str, expected_lock_rev: int) -> RollbackOutcome:
        now_ms = int(time.time() * 1000)
        with self._write_txn():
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
            return RollbackOutcome(
                previous_version=prev_version,
                active_version=target_version,
                active_digest=target_digest,
                lock_rev=new_rev,
                isolated_commits=int(isolated),
                weights=weights,
                total_samples=total_samples,
            )

    def is_frame_retracted(self, frame_seq: int) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM retracted_frames WHERE frame_seq = ?", (frame_seq,)
        ).fetchone()
        return row is not None

    def record_quarantine(self, event: QuarantineRecord) -> None:
        now_ms = int(time.time() * 1000)
        with self._write_txn():
            self._conn.execute(
                "INSERT INTO quarantine_events (frame_seq, version_id, reason, detail_json, created_ms) "
                "VALUES (?, ?, ?, ?, ?)",
                (event.frame_seq, event.version_id, event.reason, json.dumps(event.detail, sort_keys=True), now_ms),
            )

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

    # ------------------------------------------------------------------
    # Same-round continuation (同轮续算): persisted round sessions.
    # ------------------------------------------------------------------

    def _row_to_round_state(self, row: sqlite3.Row) -> RoundSessionState:
        base_w = json.loads(row["base_weights_json"])
        pub_w = json.loads(row["published_weights_json"]) if row["published_weights_json"] else None
        pub_d = json.loads(row["publish_delta_json"]) if row["publish_delta_json"] else None
        return RoundSessionState(
            round_id=row["round_id"],
            version_id=row["version_id"],
            config_digest=row["config_digest"],
            base_weights=(float(base_w[0]), float(base_w[1]), float(base_w[2]), float(base_w[3])),
            open_lock_rev=int(row["open_lock_rev"]),
            expected_stations=tuple(str(s) for s in json.loads(row["expected_stations_json"])),
            status=str(row["status"]),
            active_count=int(row["active_count"]),
            masked_count=int(row["masked_count"]),
            chunks_committed=int(row["chunks_committed"]),
            sum_bias=Decimal(row["sum_bias"]),
            sum_clearance_z=Decimal(row["sum_clearance_z"]),
            sum_amp_z=Decimal(row["sum_amp_z"]),
            sum_harmonic_z=Decimal(row["sum_harmonic_z"]),
            sum_label=Decimal(row["sum_label"]),
            sum_rpm=Decimal(row["sum_rpm"]),
            grad_bias=Decimal(row["grad_bias"]),
            grad_clearance=Decimal(row["grad_clearance"]),
            grad_amp=Decimal(row["grad_amp"]),
            grad_harmonic=Decimal(row["grad_harmonic"]),
            station_counts={str(k): int(v) for k, v in json.loads(row["station_counts_json"]).items()},
            created_ms=int(row["created_ms"]),
            updated_ms=int(row["updated_ms"]),
            published_weights=tuple(float(v) for v in pub_w) if pub_w is not None else None,
            publish_delta=tuple(float(v) for v in pub_d) if pub_d is not None else None,
            publish_lock_rev=int(row["publish_lock_rev"]) if row["publish_lock_rev"] is not None else None,
            published_ms=int(row["published_ms"]) if row["published_ms"] is not None else None,
        )

    def open_round_session(
        self,
        round_id: str,
        version_id: str,
        config_digest: str,
        base_weights: Sequence[float],
        open_lock_rev: int,
        expected_stations: Sequence[str],
    ) -> RoundSessionState:
        """Idempotently open (or re-open after restart) a round continuation session."""
        now_ms = int(time.time() * 1000)
        expected = tuple(sorted({str(s) for s in expected_stations}))
        with self._write_txn():
            row = self._conn.execute(
                "SELECT * FROM round_sessions WHERE round_id = ?", (round_id,)
            ).fetchone()
            if row is not None:
                state = self._row_to_round_state(row)
                if state.expected_stations != expected:
                    raise IdempotencyConflictError(
                        f"round {round_id} already exists with expected_stations "
                        f"{list(state.expected_stations)} != {list(expected)}"
                    )
                return state
            self._conn.execute(
                "INSERT INTO round_sessions (round_id, version_id, config_digest, base_weights_json, "
                "open_lock_rev, expected_stations_json, status, active_count, masked_count, chunks_committed, "
                "station_counts_json, created_ms, updated_ms) "
                "VALUES (?, ?, ?, ?, ?, ?, 'open', 0, 0, 0, '{}', ?, ?)",
                (
                    round_id,
                    version_id,
                    config_digest,
                    json.dumps([float(v) for v in base_weights]),
                    int(open_lock_rev),
                    json.dumps(list(expected)),
                    now_ms,
                    now_ms,
                ),
            )
            created = self._conn.execute(
                "SELECT * FROM round_sessions WHERE round_id = ?", (round_id,)
            ).fetchone()
            return self._row_to_round_state(created)

    def get_round_session(self, round_id: str) -> RoundSessionState:
        row = self._conn.execute(
            "SELECT * FROM round_sessions WHERE round_id = ?", (round_id,)
        ).fetchone()
        if row is None:
            raise RoundNotFoundError(f"round session {round_id} not found")
        return self._row_to_round_state(row)

    def list_round_sessions(self) -> list[RoundSessionState]:
        rows = self._conn.execute(
            "SELECT * FROM round_sessions ORDER BY created_ms ASC, round_id ASC"
        ).fetchall()
        return [self._row_to_round_state(r) for r in rows]

    def abort_round_session(self, round_id: str) -> RoundSessionState:
        now_ms = int(time.time() * 1000)
        with self._write_txn():
            row = self._conn.execute(
                "SELECT * FROM round_sessions WHERE round_id = ?", (round_id,)
            ).fetchone()
            if row is None:
                raise RoundNotFoundError(f"round session {round_id} not found")
            state = self._row_to_round_state(row)
            if state.status == "published":
                raise RoundStateError(f"round {round_id} already published; cannot abort")
            if state.status == "open":
                self._conn.execute(
                    "UPDATE round_sessions SET status = 'aborted', updated_ms = ? WHERE round_id = ?",
                    (now_ms, round_id),
                )
            return self.get_round_session(round_id)

    def round_station_received(self, round_id: str) -> dict[str, int]:
        rows = self._conn.execute(
            "SELECT station_id, COUNT(*) AS cnt FROM round_samples WHERE round_id = ? GROUP BY station_id",
            (round_id,),
        ).fetchall()
        return {str(r["station_id"]): int(r["cnt"]) for r in rows}

    def round_frame_seqs(self, round_id: str) -> tuple[int, ...]:
        rows = self._conn.execute(
            "SELECT DISTINCT frame_seq FROM round_samples WHERE round_id = ? ORDER BY frame_seq ASC",
            (round_id,),
        ).fetchall()
        return tuple(int(r["frame_seq"]) for r in rows)

    def _fetch_round_sample_digests(self, round_id: str, sample_ids: Sequence[str]) -> dict[str, str]:
        found: dict[str, str] = {}
        ids = list(sample_ids)
        for start in range(0, len(ids), _IN_CLAUSE_PAGE):
            page = ids[start : start + _IN_CLAUSE_PAGE]
            marks = ",".join("?" for _ in page)
            rows = self._conn.execute(
                f"SELECT sample_id, sample_digest FROM round_samples WHERE round_id = ? AND sample_id IN ({marks})",
                (round_id, *page),
            ).fetchall()
            for r in rows:
                found[str(r["sample_id"])] = str(r["sample_digest"])
        return found

    def classify_round_samples(
        self, round_id: str, sample_digests: dict[str, str]
    ) -> tuple[frozenset[str], frozenset[str]]:
        """Split chunk sample ids into (new, duplicate); conflicts on digest mismatch."""
        state = self.get_round_session(round_id)
        if state.status != "open":
            raise RoundStateError(f"round {round_id} is {state.status}; not accepting chunks")
        if not sample_digests:
            return frozenset(), frozenset()
        existing = self._fetch_round_sample_digests(round_id, list(sample_digests.keys()))
        mismatched = [
            sid for sid, digest in sample_digests.items() if sid in existing and existing[sid] != digest
        ]
        if mismatched:
            raise IdempotencyConflictError(
                f"round {round_id} sample_id(s) {sorted(mismatched)} re-uploaded with different payload"
            )
        duplicates = frozenset(sid for sid in sample_digests if sid in existing)
        new_ids = frozenset(sid for sid in sample_digests if sid not in existing)
        return new_ids, duplicates

    def commit_round_chunk(
        self,
        *,
        round_id: str,
        chunk_key: str,
        payload_digest: str,
        sample_digests: dict[str, str],
        new_samples: Sequence[RoundSampleRecord],
        delta: RoundAccumDelta,
    ) -> RoundChunkOutcome:
        """Atomically register new samples and fold the chunk delta into the round session."""
        now_ms = int(time.time() * 1000)
        new_ids = {rec.sample_id for rec in new_samples}
        expected_duplicates = set(sample_digests) - new_ids
        with self._write_txn():
            row = self._conn.execute(
                "SELECT * FROM round_sessions WHERE round_id = ?", (round_id,)
            ).fetchone()
            if row is None:
                raise RoundNotFoundError(f"round session {round_id} not found")
            state = self._row_to_round_state(row)
            if state.status != "open":
                raise RoundStateError(f"round {round_id} is {state.status}; not accepting chunks")

            chunk_row = self._conn.execute(
                "SELECT * FROM round_chunks WHERE round_id = ? AND chunk_key = ?",
                (round_id, chunk_key),
            ).fetchone()
            if chunk_row is not None:
                if str(chunk_row["payload_digest"]) != payload_digest:
                    raise IdempotencyConflictError(
                        f"chunk_key {chunk_key} already committed for round {round_id} with different payload"
                    )
                return RoundChunkOutcome(
                    round_id=round_id,
                    chunk_key=chunk_key,
                    deduplicated=True,
                    accepted_count=int(chunk_row["accepted_count"]),
                    duplicate_count=int(chunk_row["duplicate_count"]),
                    active_count=state.active_count,
                    masked_count=state.masked_count,
                    chunks_committed=state.chunks_committed,
                )

            existing_now = self._fetch_round_sample_digests(round_id, list(sample_digests.keys()))
            if set(existing_now) != expected_duplicates:
                raise RoundConcurrencyConflictError(
                    f"round {round_id} sample registry changed concurrently; retry classification"
                )
            mismatched = [sid for sid, dig in existing_now.items() if sample_digests.get(sid) != dig]
            if mismatched:
                raise IdempotencyConflictError(
                    f"round {round_id} sample_id(s) {sorted(mismatched)} re-uploaded with different payload"
                )

            self._conn.executemany(
                "INSERT INTO round_samples (round_id, sample_id, sample_digest, frame_seq, station_id, active, created_ms) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                [
                    (round_id, rec.sample_id, rec.sample_digest, rec.frame_seq, rec.station_id, 1 if rec.active else 0, now_ms)
                    for rec in new_samples
                ],
            )

            merged_stations = dict(state.station_counts)
            for st_id, cnt in delta.station_counts.items():
                merged_stations[st_id] = merged_stations.get(st_id, 0) + int(cnt)
            with _pinned_decimal_ctx():
                next_sums = {
                    field: getattr(state, field) + getattr(delta, field) for field in ROUND_SUM_FIELDS
                }
            self._conn.execute(
                "UPDATE round_sessions SET active_count = ?, masked_count = ?, chunks_committed = ?, "
                "sum_bias = ?, sum_clearance_z = ?, sum_amp_z = ?, sum_harmonic_z = ?, sum_label = ?, sum_rpm = ?, "
                "grad_bias = ?, grad_clearance = ?, grad_amp = ?, grad_harmonic = ?, "
                "station_counts_json = ?, updated_ms = ? WHERE round_id = ?",
                (
                    state.active_count + delta.active_count,
                    state.masked_count + delta.masked_count,
                    state.chunks_committed + 1,
                    str(next_sums["sum_bias"]),
                    str(next_sums["sum_clearance_z"]),
                    str(next_sums["sum_amp_z"]),
                    str(next_sums["sum_harmonic_z"]),
                    str(next_sums["sum_label"]),
                    str(next_sums["sum_rpm"]),
                    str(next_sums["grad_bias"]),
                    str(next_sums["grad_clearance"]),
                    str(next_sums["grad_amp"]),
                    str(next_sums["grad_harmonic"]),
                    json.dumps(merged_stations, sort_keys=True),
                    now_ms,
                    round_id,
                ),
            )
            self._conn.execute(
                "INSERT INTO round_chunks (round_id, chunk_key, payload_digest, accepted_count, duplicate_count, created_ms) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (round_id, chunk_key, payload_digest, len(new_samples), len(expected_duplicates), now_ms),
            )
            return RoundChunkOutcome(
                round_id=round_id,
                chunk_key=chunk_key,
                deduplicated=False,
                accepted_count=len(new_samples),
                duplicate_count=len(expected_duplicates),
                active_count=state.active_count + delta.active_count,
                masked_count=state.masked_count + delta.masked_count,
                chunks_committed=state.chunks_committed + 1,
            )

    def publish_round_session(
        self,
        *,
        round_id: str,
        weight_delta: Sequence[float],
        sample_count: int,
        frame_seqs: Sequence[int],
        payload_digest: str,
    ) -> RoundPublishOutcome:
        """Adjudicate and atomically publish round weights into the ledger (single transaction)."""
        now_ms = int(time.time() * 1000)
        with self._write_txn():
            row = self._conn.execute(
                "SELECT * FROM round_sessions WHERE round_id = ?", (round_id,)
            ).fetchone()
            if row is None:
                raise RoundNotFoundError(f"round session {round_id} not found")
            state = self._row_to_round_state(row)
            ledger = self._conn.execute("SELECT * FROM ledger_state WHERE singleton_id = 1").fetchone()
            if state.status == "published":
                return RoundPublishOutcome(
                    round_id=round_id,
                    deduplicated=True,
                    lock_rev=int(state.publish_lock_rev),
                    active_version=state.version_id,
                    weights=tuple(state.published_weights),
                    total_samples=int(ledger["total_samples"]),
                    sample_count=state.active_count,
                    weight_delta=tuple(state.publish_delta),
                )
            if state.status != "open":
                raise RoundStateError(f"round {round_id} is {state.status}; cannot publish")

            reasons: list[str] = []
            if state.version_id != ledger["active_version"] or state.config_digest != ledger["active_digest"]:
                reasons.append("stale_calibration")
            if state.open_lock_rev != int(ledger["lock_rev"]):
                reasons.append("ledger_advanced")
            received_rows = self._conn.execute(
                "SELECT DISTINCT station_id FROM round_samples WHERE round_id = ?", (round_id,)
            ).fetchall()
            received = {str(r["station_id"]) for r in received_rows}
            missing = [s for s in state.expected_stations if s not in received]
            if missing:
                reasons.append("stations_missing:" + ",".join(missing))
            retracted_rows = self._conn.execute("SELECT frame_seq FROM retracted_frames").fetchall()
            retracted_set = {int(r["frame_seq"]) for r in retracted_rows}
            bad_frames = sorted(set(int(s) for s in frame_seqs) & retracted_set)
            if bad_frames:
                reasons.append("retracted_frames:" + ",".join(str(s) for s in bad_frames))
            if any(not math.isfinite(float(v)) for v in weight_delta):
                reasons.append("non_finite_weight_delta")
            if reasons:
                raise RoundPublishError(
                    f"round {round_id} not publishable: {'; '.join(reasons)}", reasons
                )

            self._conn.execute(
                "INSERT INTO batch_commits (idempotency_key, version_id, config_digest, frame_seqs_json, "
                "sample_count, weight_delta_json, payload_digest, retracted, created_ms) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?)",
                (
                    f"round:{round_id}",
                    state.version_id,
                    state.config_digest,
                    json.dumps([int(s) for s in frame_seqs]),
                    int(sample_count),
                    json.dumps([float(v) for v in weight_delta]),
                    payload_digest,
                    now_ms,
                ),
            )
            weights, total_samples = self._recompute_active_totals(state.version_id, state.config_digest)
            new_rev = int(ledger["lock_rev"]) + 1
            self._conn.execute(
                "UPDATE ledger_state SET lock_rev = ?, weights_json = ?, total_samples = ?, updated_ms = ? "
                "WHERE singleton_id = 1",
                (new_rev, json.dumps(list(weights)), total_samples, now_ms),
            )
            self._conn.execute(
                "UPDATE round_sessions SET status = 'published', published_weights_json = ?, "
                "publish_delta_json = ?, publish_lock_rev = ?, published_ms = ?, updated_ms = ? "
                "WHERE round_id = ?",
                (
                    json.dumps(list(weights)),
                    json.dumps([float(v) for v in weight_delta]),
                    new_rev,
                    now_ms,
                    now_ms,
                    round_id,
                ),
            )
            return RoundPublishOutcome(
                round_id=round_id,
                deduplicated=False,
                lock_rev=new_rev,
                active_version=state.version_id,
                weights=weights,
                total_samples=total_samples,
                sample_count=int(sample_count),
                weight_delta=tuple(float(v) for v in weight_delta),
            )
