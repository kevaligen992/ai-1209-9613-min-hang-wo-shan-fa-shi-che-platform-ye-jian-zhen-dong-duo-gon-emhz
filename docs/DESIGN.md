# Architecture & Design

## Module Dependency DAG

The seven domain packages form a strict directed acyclic graph with cross-module imports restricted to public package facades (`__init__.py`, `contracts.py`, `service.py`):

1. `hangar_wal_store` (persistence root, zero internal domain dependencies)
2. `testcell_vib_feed` -> `hangar_wal_store`
3. `blade_gap_masker` -> `testcell_vib_feed`, `hangar_wal_store`
4. `flutter_shard_sum` -> `blade_gap_masker`
5. `rotor_grad_accum` -> `flutter_shard_sum`, `hangar_wal_store`
6. `harmonic_outlier_gate` -> `rotor_grad_accum`, `flutter_shard_sum`, `hangar_wal_store`
7. `tip_order_replay` -> `testcell_vib_feed`, `blade_gap_masker`, `flutter_shard_sum`, `rotor_grad_accum`, `harmonic_outlier_gate`

`coordinator.py` wires these services with a shared `hangar_wal_store` instance to execute micro-batch ingestion, late-frame retraction, and calibration rollback.

## Calibration Version Propagation & Isolation

- `hangar_wal_store` persists calibration rule versions (`version_id`, `config_digest`, `lock_rev`, `active`) in SQLite WAL mode with `BEGIN IMMEDIATE` optimistic concurrency control.
- Every downstream computation binds its inputs and intermediate state to `(version_id, config_digest)`:
  - `testcell_vib_feed` stamps each frame with the active `calibration_rev` and evaluates `capture_ts_ms <= window_cutoff_ms`.
  - `blade_gap_masker` caches per-station summary diagnostics keyed by `config_digest` and rejects mismatched calibration digests.
  - `rotor_grad_accum` maintains gradient accumulators keyed by `(version_id, config_digest)` and blocks updates from superseded or rolled-back digests.
  - `harmonic_outlier_gate` validates active digest parity and retraction logs before admitting weight commits.
- When a calibration rollback or late-frame retraction occurs, `hangar_wal_store` increments `lock_rev`, updates the active calibration pointer or frame retraction ledger, and rebuilds active totals from non-retracted entries.

## Numerical Alignment & Invariance Guarantees

- **Strided DAQ Layout Normalization**: Non-contiguous or transposed station-by-time arrays are resolved through explicit `(offset, row_stride, col_stride)` indexing prior to masking.
- **Zero-Contribution Masking**: Inactive sensors, missing sentinels, padding slots, and future-fenced frames are assigned `active_mask=False`, contributing zero to valid sample counts, centered sums, variance estimates, and gradients. An all-masked batch produces exact zero gradient rather than undefined division.
- **Offset-Safe Dispersion & Scale**: Station amplitude and clearance moments are accumulated relative to a dynamic reference shift in incremental single-pass form, avoiding destructive cancellation under large DC offsets and clamping variance below floor to a safe zero-dispersion state.
- **Canonical Reduction & Precision**: Station contributions are sorted by a deterministic composite key `(station_id, blade_index, frame_seq, sample_id)` and folded with fixed-scale high-precision `Decimal` arithmetic so arbitrary micro-batch splits, sharding boundaries, and input permutations produce identical results.
- **Surge Log-Domain Weighting**: Acoustic harmonic risk weights shift logits by the finite sample maximum prior to exponentiation, preventing overflow or underflow under extreme burst amplitudes.
