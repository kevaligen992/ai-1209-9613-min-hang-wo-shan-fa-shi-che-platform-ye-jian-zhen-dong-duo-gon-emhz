# Technical Specification

## Data Contracts

### Calibration Snapshot (`CalibrationVersion`)
- `version_id`: Unique string identifier (e.g. `cal-v1.0`).
- `config_digest`: SHA-256 hex digest of canonical calibration parameters.
- `nominal_clearance_um`, `clearance_scale_um`: Blade tip clearance centering and scale.
- `nominal_amp_um`, `amp_scale_um`: Vibration amplitude centering and scale.
- `nominal_harmonic_db`, `harmonic_scale_db`: Acoustic harmonic baseline and scale.
- `base_lr`, `rpm_decay_rate`, `grad_clip_norm`: Flutter optimizer step schedule and gradient norm ceiling.
- `burst_z_threshold`, `burst_damping_factor`: Acoustic outlier gating threshold and damping factor.
- `variance_floor`: Minimum dispersion floor protecting zero-variance channels.

### Sensor Reading (`StationFrame`)
- `sample_id`: Unique sample identifier within a frame.
- `frame_seq`: Monotonic frame sequence number.
- `station_id`: Circumferential probe station identifier (e.g. `ST-01`).
- `blade_index`: Rotor blade index (`0..N-1`).
- `rpm`: Shaft speed at capture time.
- `capture_ts_ms`: Acquisition timestamp in epoch milliseconds.
- `tip_clearance_um`: Measured tip clearance in micrometers.
- `vib_amp_um`: Vibration peak-to-peak amplitude in micrometers.
- `harmonic_db`: Acoustic harmonic band level in dB.
- `flutter_label`: Target flutter risk score `[0.0, 1.0]`.
- `probe_online`: Hardware probe health flag.
- `is_padding`: Synthetic slot indicator.

## CLI Commands

- `demo`: Executes an end-to-end workflow (calibration seed, micro-batch commit, late-frame retraction, calibration upgrade & rollback verification) and prints JSON diagnostics.
- `bench --items N`: Measures throughput, P95 latency, and `tracemalloc` peak memory across `N` samples.
- `fault-replay`: Verifies permutation parity, batch-size split parity (`1`, `3`, `N`, sharded), blind-zone masking, large DC-offset invariance, extreme surge stability, and rollback isolation.
- `round-replay --items N --seed S`: Replays the same-round continuation fault scenario — irregular shuffled chunk uploads, mid-round crash and resume on the persisted ledger, same-chunk retries, re-split retries under new keys, adjudicated publish — and asserts the published weights exactly equal the single full-batch reference. Exit code is non-zero on any parity or dedup violation.
- `serve --host H --port P`: Starts the `ThreadingHTTPServer` endpoint listener.

## Same-Round Continuation (同轮续算)

A **round session** binds one test round to the calibration and ledger weights frozen at open time (`base_weights`, `open_lock_rev`, `expected_stations`). Chunks of the round may arrive in any number of uploads, any order, and any split:

- **Sample-level idempotency**: every received sample is registered under `(round_id, sample_id)` with a canonical payload digest. Re-uploads (same chunk key, re-split keys, or post-crash retries) deduplicate exactly; the same `sample_id` carrying a different payload raises `IdempotencyConflictError`.
- **Exact accumulation**: per-chunk sufficient statistics (feature/label/rpm sums and gradients evaluated against the frozen `base_weights`) are merged as high-precision `Decimal` running totals inside the same `BEGIN IMMEDIATE` transaction that registers the chunk's samples — crash-safe, never double-counted, never lost.
- **Provisional visibility**: `round_status` computes provisional weights and the flutter adjudication from the current totals at any time; while any expected station is missing the verdict stays `provisional`.
- **System-adjudicated publish**: publish is rejected (`RoundPublishError`, HTTP 422) with explicit reasons — `stations_missing:<ids>`, `stale_calibration`, `ledger_advanced`, `retracted_frames:<seqs>`, `non_finite_weight_delta`. On success the official weights, the `batch_commits` row (`idempotency_key = round:<round_id>`), and the session's `published` state take effect in one transaction; re-publishing is a deduplicated no-op.

## HTTP API Endpoints

- `GET /healthz`: Liveness and active calibration revision summary.
- `GET /routes`: List of registered API routes.
- `GET /api/v1/calibrations`: Active and historical calibration versions plus current `lock_rev`.
- `POST /api/v1/calibrations/rollback`: Optimistic-locked calibration rollback (`target_version`, `expected_lock_rev`).
- `POST /api/v1/testcell/ingest`: Ingest a batch of station readings with `idempotency_key`, `window_cutoff_ms`, and optional `batch_size`.
- `POST /api/v1/frames/retract`: Retract a late or corrupted `frame_seq` (`expected_lock_rev`) and recompute active ledger totals.
- `GET /api/v1/ledger/summary`: Current committed batch count, active weight vector, retracted frames, and quarantined anomalies.
- `POST /api/v1/rounds/open`: Open (idempotently re-open) a round session (`round_id`, `expected_stations[]`).
- `POST /api/v1/rounds/chunk`: Upload one chunk of a round (`round_id`, `chunk_key`, `frames[]`, `window_cutoff_ms`, optional `batch_size`); returns accepted/duplicate sample counts and provisional weights.
- `GET /api/v1/rounds/status?round_id=R`: Mid-round view — provisional weights, station coverage, flutter adjudication, and publish block reasons.
- `POST /api/v1/rounds/publish`: System-adjudicated atomic publish (`round_id`); `422` with `reasons` when the round is not publishable.
- `POST /api/v1/rounds/abort`: Abort an open round session (`round_id`).
