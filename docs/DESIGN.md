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

## Same-Round Continuation (同轮续算)

Splitting one test round into several uploads must produce the same official weights as the full batch, and retries after interruptions must neither re-record nor miss samples. The classic `ingest_and_update` path finalizes one optimizer step per upload, which inherently diverges under re-splitting; the round session closes this gap:

- **Frozen base per round**: `open_round` binds the session to the active `(version_id, config_digest)` and snapshots the ledger weights as `base_weights` plus `open_lock_rev`. Every chunk's gradients are evaluated against this frozen base, so merged sufficient statistics are chunking- and order-invariant by construction (exact `Decimal` sums are associative here).
- **Persisted accumulation**: `round_sessions` holds running `Decimal` totals (feature/label/rpm sums, gradient sums, per-station active counts); `round_samples` is the `(round_id, sample_id)` idempotency registry with canonical payload digests; `round_chunks` records `(round_id, chunk_key)` payload digests. `commit_round_chunk` registers new samples and folds the chunk delta in a single `BEGIN IMMEDIATE` transaction, so a crash can leave neither half-applied sums nor unregistered samples. A classify/commit fence (`RoundConcurrencyConflictError` + bounded coordinator retry) keeps concurrent chunk uploads correct under racing retries.
- **Identical settlement math**: `RotorGradAccumService.compute_step` is the shared pure finalization (mean gradient, RPM-decayed learning rate, norm clipping, single step from base weights) used by the in-memory bucket path, the mid-round provisional view, and publish. Published weights therefore equal the full-batch result bit-for-bit, including on non-zero base weights.
- **Mid-run adjudication**: `HarmonicOutlierGateService.assess_round_risk` derives the flutter verdict from the accumulated round means; it stays `provisional` while any expected station is missing, because late stations shift the means and can flip the determination.
- **Atomic, adjudicated publish**: `publish_round_session` re-validates everything inside the commit transaction — round open, calibration still active, ledger untouched since open (`open_lock_rev == lock_rev`), all expected stations received, no retracted frames, finite delta — then inserts the `batch_commits` row (`round:<round_id>`), rebuilds ledger totals, bumps `lock_rev`, and marks the session published in one transaction. Official weights and the ledger take effect atomically; re-publish deduplicates.
- **Budget**: chunk processing is streaming (one chunk in memory at a time, registry rows live in SQLite), so peak memory stays at or below the full-batch baseline and elapsed time stays linear; `run_round_bench` reports both against the `run_linear_bench` baseline.
