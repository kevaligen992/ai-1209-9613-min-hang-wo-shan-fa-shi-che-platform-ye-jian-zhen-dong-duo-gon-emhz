> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# turbofan_tip_vib

Multi-station blade-tip clearance, acoustic harmonic, and vibration reduction engine for civil turbofan test cells, implemented purely with the Python 3.11 standard library.

## Quick Start (Local Pure Python 3.11)

Zero third-party dependencies — run directly with Python 3.11 standard library:

```bash
# 1. Run full sub-second unit test suite
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
PYTHONPATH=src pytest -q

# 2. Probe CLI pipelines and benchmarks directly
PYTHONPATH=src python3 -m turbofan_tip_vib.cli demo
PYTHONPATH=src python3 -m turbofan_tip_vib.cli bench --items 400
PYTHONPATH=src python3 -m turbofan_tip_vib.cli fault-replay
PYTHONPATH=src python3 -m turbofan_tip_vib.cli round-replay

# 3. Start local stdlib HTTP API server
PYTHONPATH=src python3 -m turbofan_tip_vib.cli serve --host 0.0.0.0 --port 8000
```

## Overview

`turbofan_tip_vib` processes multi-station optical/eddy-current tip-clearance probes and acoustic pressure transducers across RPM bands. It enforces:

- **Order- and split-invariant reduction**: single-frame, micro-batch, full-batch, arbitrary station permutations, and multi-shard merges produce identical flutter risk features and gradient updates.
- **Same-round continuation (同轮续算)**: one test round uploaded in multiple chunks — arbitrarily split, shuffled, retried after crashes, or re-split under new keys — accumulates into a persisted round session and publishes official weights bit-identical to the single full-batch computation. Sample-level idempotency in the WAL ledger guarantees concurrent retries and interruption recovery neither re-record nor miss received samples.
- **Mid-run visibility & adjudicated publish**: provisional weights and the flutter verdict are queryable mid-round; the verdict stays provisional while expected stations are missing, and the system atomically publishes official weights together with the ledger commit only when the round is complete, calibration-current, and ledger-consistent.
- **Zero-contribution masking**: blind-zone probes, sentinel readings, padding slots, and future-timestamped frames are isolated with exact zero weight and zero contamination of batch moments or gradients.
- **Extreme-scale numerical stability**: DC-offset clearance signals, zero-variance flatline channels, and high-amplitude surge harmonic bursts remain finite and drift-free.
- **Cross-module calibration versioning & retraction**: SQLite WAL ledger manages calibration snapshots with optimistic locking, idempotent batch commits, late-frame retraction, and rollback isolation across scaling, gradient accumulation, and outlier gating.

## Project Structure

- `src/turbofan_tip_vib/hangar_wal_store/`: SQLite WAL calibration ledger, optimistic locks, idempotency registry, late-frame retraction, and persisted same-round sessions (sample registry, exact accumulators, atomic publish).
- `src/turbofan_tip_vib/testcell_vib_feed/`: DAQ strided/transposed frame slicing, sentinel detection, RPM windowing, and future-frame fence.
- `src/turbofan_tip_vib/blade_gap_masker/`: Calibration-bound feature scaling, blind-zone masking, and shifted centered moment statistics.
- `src/turbofan_tip_vib/flutter_shard_sum/`: Canonical key sorting and high-precision associative shard reduction.
- `src/turbofan_tip_vib/rotor_grad_accum/`: Calibration-scoped gradient accumulation, norm clipping, RPM-decay step scheduling, and the shared pure step finalization.
- `src/turbofan_tip_vib/harmonic_outlier_gate/`: Surge harmonic log-domain weighting, outlier damping, stale-version admission fence, and mid-round flutter adjudication.
- `src/turbofan_tip_vib/tip_order_replay/`: Permutation/split parity verifier and linear-time `tracemalloc` benchmark probe.
- `src/turbofan_tip_vib/coordinator.py`: End-to-end test-cell execution orchestrator, including same-round continuation (`open_round` / `ingest_round_chunk` / `round_status` / `publish_round`) and round replay/bench probes.
- `src/turbofan_tip_vib/http_api.py`: `ThreadingHTTPServer` JSON API (`/healthz`, `/routes`, `/api/v1/...`).
- `src/turbofan_tip_vib/cli.py`: CLI entrypoints (`demo`, `bench`, `fault-replay`, `round-replay`, `serve`).

## Optional Docker Compose Deployment

Single `app` service container (no external databases or message brokers; maps host `18372` -> `8000`):

```bash
docker compose up -d --build
curl -fsS http://127.0.0.1:18372/healthz
docker compose down --remove-orphans -v
```
