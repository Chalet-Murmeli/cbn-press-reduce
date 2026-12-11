"""Data contracts for pre/post-commit verification and batch audit telemetry."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class VerifyPolicy:
    """Thresholds controlling anomalous synthesis batch hold decisions."""

    max_parity_deviation: float = 1e-11
    max_fault_ratio: float = 0.50
    max_quarantine_ratio: float = 0.60
    max_acceptable_loss: float = 100.0
    min_active_samples: int = 1


@dataclass(frozen=True)
class ParityCheckReport:
    """Comparison between micro-batch sharded reduction and full-batch reference."""

    micro_batch_size: int
    shard_count: int
    max_abs_diff: float
    within_tolerance: bool
    checksum_verified: bool
    hold_triggered: bool
    hold_reason: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize pre/post-commit parity report."""
        return asdict(self)


@dataclass(frozen=True)
class BatchPipelineResult:
    """Full end-to-end outcome for one submitted six-anvil synthesis batch."""

    batch_key: str
    status: str
    idempotent_replay: bool
    recipe_id: str
    recipe_version: int
    ckpt_id: int | None
    step_index: int
    weights: tuple[float, ...]
    bias: float
    active_count: int
    blank_count: int
    future_excluded: int
    fault_count: int
    downweighted_count: int
    quarantined_count: int
    mean_loss: float
    parity: ParityCheckReport

    def to_dict(self) -> dict[str, Any]:
        """Serialize full batch execution result for CLI and HTTP API responses."""
        data = asdict(self)
        data["weights"] = list(self.weights)
        return data


@dataclass(frozen=True)
class PressCommitAudit:
    """Aggregated verification telemetry over all recorded press batch commits."""

    total_commits: int
    committed_count: int
    held_count: int
    retracted_count: int
    rolled_back_count: int
    max_observed_deviation: float
    latest_ckpt_id: int
    latest_checksum_valid: bool
    active_recipe_id: str
    active_recipe_version: int
    shielded_anvils_total: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize aggregated verification audit summary."""
        return asdict(self)
