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
- `serve --host H --port P`: Starts the `ThreadingHTTPServer` endpoint listener.

## HTTP API Endpoints

- `GET /healthz`: Liveness and active calibration revision summary.
- `GET /routes`: List of registered API routes.
- `GET /api/v1/calibrations`: Active and historical calibration versions plus current `lock_rev`.
- `POST /api/v1/calibrations/rollback`: Optimistic-locked calibration rollback (`target_version`, `expected_lock_rev`).
- `POST /api/v1/testcell/ingest`: Ingest a batch of station readings with `idempotency_key`, `window_cutoff_ms`, and optional `batch_size`.
- `POST /api/v1/frames/retract`: Retract a late or corrupted `frame_seq` (`expected_lock_rev`) and recompute active ledger totals.
- `GET /api/v1/ledger/summary`: Current committed batch count, active weight vector, retracted frames, and quarantined anomalies.
