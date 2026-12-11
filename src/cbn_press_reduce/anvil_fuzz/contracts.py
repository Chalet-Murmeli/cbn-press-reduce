"""Data contracts for five-way numeric parity fuzzing, fault replay, and memory benching."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class SyntheticChamberConfig:
    """Parameters governing synthetic six-anvil cBN synthesis stream generation."""

    sample_count: int = 120
    seed: int = 1103
    press_count: int = 3
    base_ts: int = 1_735_689_600
    blank_ratio: float = 0.0
    future_ratio: float = 0.0
    fault_ratio: float = 0.0
    overpressure_ratio: float = 0.0
    temp_offset_k: float = 0.0


@dataclass(frozen=True)
class FiveWayParityReport:
    """Comparison across single, micro, full, shuffled, and blank-masked reductions."""

    sample_count: int
    active_count: int
    micro_batch_size: int
    max_weight_diff: float
    max_bias_diff: float
    max_loss_diff: float
    overall_max_diff: float
    equivalent: bool
    mode_losses: dict[str, float]
    reference_weights: tuple[float, ...]
    reference_bias: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize five-way parity report."""
        data = asdict(self)
        data["reference_weights"] = list(self.reference_weights)
        return data


@dataclass(frozen=True)
class DirtySwitchReplayReport:
    """Verification report from replaying concurrency, retraction, and sensor-fault scenarios."""

    optimistic_lock_rejected: bool
    stale_recipe_commit_rejected: bool
    late_shard_retraction_exact: bool
    rollback_isolation_exact: bool
    extreme_offset_finite: bool
    broken_thermocouple_isolated: bool
    all_passed: bool
    details: dict[str, Any]
    missing_axis_weight_held: bool = False
    eccentric_delta_matches_measurement: bool = False
    rollback_reconciliation_exact: bool = False
    concurrent_reconciliation_consistent: bool = False
    split_batch_parity_exact: bool = False
    stress_baseline_within_limits: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize fault-replay verification report."""
        return asdict(self)


@dataclass(frozen=True)
class MemoryBenchReport:
    """Streaming throughput and bounded-memory tracemalloc benchmark telemetry."""

    items: int
    batches: int
    batch_size: int
    elapsed_ms: float
    samples_per_sec: float
    current_mem_kib: float
    peak_mem_kib: float
    peak_per_item_bytes: float
    final_step_index: int
    final_loss: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize streaming memory and throughput metrics."""
        return {
            "items": self.items,
            "batches": self.batches,
            "batch_size": self.batch_size,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "samples_per_sec": round(self.samples_per_sec, 1),
            "current_mem_kib": round(self.current_mem_kib, 2),
            "peak_mem_kib": round(self.peak_mem_kib, 2),
            "peak_per_item_bytes": round(self.peak_per_item_bytes, 2),
            "final_step_index": self.final_step_index,
            "final_loss": self.final_loss,
        }


@dataclass(frozen=True)
class SplitBatchParityReport:
    """Equivalence between a whole batch and its out-of-order split-slice submission."""

    cycles: int
    slice_count: int
    micro_batch_size: int
    full_batch_key: str
    split_batch_key: str
    full_status: str
    split_status: str
    max_weight_diff: float
    max_bias_diff: float
    max_mean_loss_diff: float
    max_eccentric_delta_diff: float
    full_evidence_count: int
    split_evidence_count: int
    full_record_count: int
    split_record_count: int
    equivalent: bool
    details: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Serialize split-batch parity report."""
        return asdict(self)


@dataclass(frozen=True)
class ScenarioBenchResult:
    """One large-offset / broken-thermocouple stress scenario against the baseline envelope."""

    scenario: str
    bench: MemoryBenchReport
    baseline_elapsed_ms: float
    baseline_peak_mem_kib: float
    peak_within_baseline: bool
    elapsed_within_baseline: bool
    within_baseline: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize scenario bench result with baseline comparison."""
        data = asdict(self)
        data["bench"] = self.bench.to_dict()
        return data


@dataclass(frozen=True)
class StressBenchReport:
    """Combined baseline + extreme-condition streaming benchmark comparison."""

    items: int
    batches: int
    baseline: MemoryBenchReport
    scenarios: tuple[ScenarioBenchResult, ...]
    peak_limit_kib: float
    elapsed_limit_ms: float
    all_within_baseline: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize the full stress benchmark envelope report."""
        return {
            "items": self.items,
            "batches": self.batches,
            "peak_limit_kib": self.peak_limit_kib,
            "elapsed_limit_ms": self.elapsed_limit_ms,
            "all_within_baseline": self.all_within_baseline,
            "baseline": self.baseline.to_dict(),
            "scenarios": [item.to_dict() for item in self.scenarios],
        }
