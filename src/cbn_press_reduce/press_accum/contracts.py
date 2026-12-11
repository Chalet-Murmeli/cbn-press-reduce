"""Data contracts for immutable synthesis model states and gradient step updates."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

from cbn_press_reduce.cycle_ledger.contracts import AnvilCheckpoint


@dataclass(frozen=True)
class AccumulationConfig:
    """Guardrail parameters for step accumulation and weight-norm bounding."""

    max_weight_norm: float = 25.0
    min_learning_rate: float = 1e-5
    allow_noop_empty_step: bool = True


@dataclass(frozen=True)
class ClipTelemetry:
    """Diagnostics for gradient norm clipping and adaptive learning rate schedule."""

    raw_grad_norm: float
    clipped_grad_norm: float
    was_clipped: bool
    clip_ratio: float
    effective_lr: float
    weight_norm_before: float
    weight_norm_after: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize gradient clipping telemetry."""
        return asdict(self)


@dataclass(frozen=True)
class PressModelState:
    """Immutable parameter state for the six-anvil chamber calibration regressor."""

    weights: tuple[float, float, float, float, float]
    bias: float
    step_index: int
    recipe_id: str
    recipe_version: int
    cumulative_samples: int

    @property
    def weight_norm(self) -> float:
        """Return Euclidean norm of the 5-dimensional calibration weight vector."""
        return math.sqrt(sum(w * w for w in self.weights))

    @classmethod
    def from_checkpoint(cls, checkpoint: AnvilCheckpoint) -> PressModelState:
        """Hydrate immutable model state from a persisted ledger checkpoint."""
        if len(checkpoint.weights) != 5:
            raise ValueError(f"Expected 5 weights in checkpoint, got {len(checkpoint.weights)}")
        w = checkpoint.weights
        return cls(
            weights=(w[0], w[1], w[2], w[3], w[4]),
            bias=checkpoint.bias,
            step_index=checkpoint.step_index,
            recipe_id=checkpoint.recipe_id,
            recipe_version=checkpoint.recipe_version,
            cumulative_samples=checkpoint.sample_count,
        )

    def max_param_diff(self, other: PressModelState) -> float:
        """Compute L-infinity difference across weights and bias."""
        return max([abs(a - b) for a, b in zip(self.weights, other.weights)] + [abs(self.bias - other.bias)])

    def to_dict(self) -> dict[str, Any]:
        """Serialize model state."""
        data = asdict(self)
        data["weights"] = list(self.weights)
        data["weight_norm"] = self.weight_norm
        return data


@dataclass(frozen=True)
class StepUpdateResult:
    """Result of applying a deterministic synthesis gradient step."""

    previous_state: PressModelState
    next_state: PressModelState
    telemetry: ClipTelemetry
    mean_loss: float
    active_samples: int
    applied: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize step update outcome."""
        return {
            "next_state": self.next_state.to_dict(),
            "telemetry": self.telemetry.to_dict(),
            "mean_loss": self.mean_loss,
            "active_samples": self.active_samples,
            "applied": self.applied,
        }
