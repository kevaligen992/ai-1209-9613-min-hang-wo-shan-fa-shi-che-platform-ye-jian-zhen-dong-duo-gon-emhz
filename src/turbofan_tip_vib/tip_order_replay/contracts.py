from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ParityCheckReport:
    sample_count: int
    active_count: int
    single_vs_full_max_diff: float
    micro_vs_full_max_diff: float
    shuffle_vs_full_max_diff: float
    sharded_vs_full_max_diff: float
    padded_vs_clean_max_diff: float
    all_passed: bool
    reference_weights: tuple[float, float, float, float]
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_count": self.sample_count,
            "active_count": self.active_count,
            "single_vs_full_max_diff": self.single_vs_full_max_diff,
            "micro_vs_full_max_diff": self.micro_vs_full_max_diff,
            "shuffle_vs_full_max_diff": self.shuffle_vs_full_max_diff,
            "sharded_vs_full_max_diff": self.sharded_vs_full_max_diff,
            "padded_vs_clean_max_diff": self.padded_vs_clean_max_diff,
            "all_passed": self.all_passed,
            "reference_weights": list(self.reference_weights),
            "details": self.details,
        }


@dataclass(frozen=True)
class LinearBenchReport:
    items: int
    batch_size: int
    batches: int
    elapsed_ms: float
    throughput_items_per_sec: float
    p95_batch_ms: float
    peak_memory_kb: float
    final_weights: tuple[float, float, float, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "items": self.items,
            "batch_size": self.batch_size,
            "batches": self.batches,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "throughput_items_per_sec": round(self.throughput_items_per_sec, 2),
            "p95_batch_ms": round(self.p95_batch_ms, 4),
            "peak_memory_kb": round(self.peak_memory_kb, 2),
            "final_weights": list(self.final_weights),
        }
