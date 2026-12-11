"""Public contracts for exact fixed-point six-anvil gradient shard merging."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

FEATURE_DIM: int = 5
TICK_SCALE: int = 10**15


@dataclass(frozen=True)
class GradientShard:
    """Commutative and associative integer-tick gradient accumulator for a shard."""

    shard_id: str
    grad_ticks: tuple[int, int, int, int, int]
    bias_tick: int
    loss_tick: int
    weight_tick: int
    active_count: int
    masked_count: int
    axis_counts: tuple[tuple[str, int], ...] = ()

    @classmethod
    def identity(cls, shard_id: str = "empty") -> GradientShard:
        """Return the monoid identity element contributing zero to any merge."""
        return cls(
            shard_id=shard_id,
            grad_ticks=(0, 0, 0, 0, 0),
            bias_tick=0,
            loss_tick=0,
            weight_tick=0,
            active_count=0,
            masked_count=0,
            axis_counts=(),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize integer-tick shard for wire transport or inspection."""
        return {
            "shard_id": self.shard_id,
            "grad_ticks": list(self.grad_ticks),
            "bias_tick": self.bias_tick,
            "loss_tick": self.loss_tick,
            "weight_tick": self.weight_tick,
            "active_count": self.active_count,
            "masked_count": self.masked_count,
            "axis_counts": dict(self.axis_counts),
        }


@dataclass(frozen=True)
class AxisReductionSummary:
    """Per-axis reduction telemetry for one orthogonal anvil channel."""

    anvil_axis: str
    active_count: int
    effective_weight_sum: float
    mean_loss: float
    mean_residual_gpa: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize per-axis residual telemetry."""
        return {
            "anvil_axis": self.anvil_axis,
            "active_count": self.active_count,
            "effective_weight_sum": self.effective_weight_sum,
            "mean_loss": self.mean_loss,
            "mean_residual_gpa": self.mean_residual_gpa,
        }


@dataclass(frozen=True)
class MergedGradientResult:
    """Finalized order-invariant mean gradient vector and loss statistics."""

    mean_grad: tuple[float, float, float, float, float]
    mean_bias_grad: float
    mean_loss: float
    total_weight: float
    active_count: int
    masked_count: int
    combined_shard: GradientShard

    def max_abs_diff(self, other: MergedGradientResult) -> float:
        """Compute L-infinity difference across gradients, bias gradient, and loss."""
        diffs = [abs(a - b) for a, b in zip(self.mean_grad, other.mean_grad)]
        diffs.append(abs(self.mean_bias_grad - other.mean_bias_grad))
        diffs.append(abs(self.mean_loss - other.mean_loss))
        return max(diffs) if diffs else 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize finalized merged gradient payload."""
        return {
            "mean_grad": list(self.mean_grad),
            "mean_bias_grad": self.mean_bias_grad,
            "mean_loss": self.mean_loss,
            "total_weight": self.total_weight,
            "active_count": self.active_count,
            "masked_count": self.masked_count,
        }
