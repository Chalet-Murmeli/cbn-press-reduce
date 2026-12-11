"""Data contracts and domain errors for the SQLite WAL synthesis cycle ledger."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any


class OptimisticLockError(RuntimeError):
    """Raised when a recipe version update fails optimistic concurrency validation."""


class RecipeMismatchError(RuntimeError):
    """Raised when an in-flight batch tries to commit against a stale recipe version."""


@dataclass(frozen=True)
class SynthesisRecipe:
    """Versioned six-anvil cBN synthesis calibration and safety policy."""

    recipe_id: str
    version: int
    active: bool
    baseline_oil_mpa: float = 78.0
    baseline_power_kw: float = 8.2
    baseline_temp_k: float = 1650.0
    baseline_seal_mm: float = 2.8
    baseline_hold_min: float = 18.0
    scale_oil_mpa: float = 12.0
    scale_power_kw: float = 3.0
    scale_temp_k: float = 120.0
    scale_seal_mm: float = 0.8
    scale_hold_min: float = 10.0
    overpressure_delta_mpa: float = 14.0
    max_safe_oil_mpa: float = 112.0
    clip_norm: float = 2.5
    base_lr: float = 0.08
    lr_decay: float = 0.05
    l2_reg: float = 1e-4
    notes: str = ""
    created_at: str = ""

    def baselines_tuple(self) -> tuple[float, float, float, float, float]:
        """Return ordered channel baselines matching physical sensor order."""
        return (
            self.baseline_oil_mpa,
            self.baseline_power_kw,
            self.baseline_temp_k,
            self.baseline_seal_mm,
            self.baseline_hold_min,
        )

    def scales_tuple(self) -> tuple[float, float, float, float, float]:
        """Return ordered channel scales matching physical sensor order."""
        return (
            self.scale_oil_mpa,
            self.scale_power_kw,
            self.scale_temp_k,
            self.scale_seal_mm,
            self.scale_hold_min,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize recipe parameters to a JSON-friendly dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class AnvilCheckpoint:
    """Persisted model weights snapshot linked to a recipe version."""

    ckpt_id: int
    recipe_id: str
    recipe_version: int
    step_index: int
    weights: tuple[float, ...]
    bias: float
    sample_count: int
    weight_norm: float
    checksum: str
    rolled_back: bool
    created_at: str

    @staticmethod
    def compute_checksum(
        recipe_id: str,
        recipe_version: int,
        step_index: int,
        weights: tuple[float, ...],
        bias: float,
    ) -> str:
        """Compute deterministic SHA-256 integrity digest for a checkpoint state."""
        payload = json.dumps(
            {
                "recipe_id": recipe_id,
                "recipe_version": recipe_version,
                "step_index": step_index,
                "weights": [round(float(w), 12) for w in weights],
                "bias": round(float(bias), 12),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]

    def to_dict(self) -> dict[str, Any]:
        """Serialize checkpoint metadata and parameter values."""
        data = asdict(self)
        data["weights"] = list(self.weights)
        return data


@dataclass(frozen=True)
class PressBatchCommit:
    """Audit record for an idempotent synthesis micro-batch commit or hold."""

    commit_id: int
    batch_key: str
    recipe_id: str
    recipe_version: int
    ckpt_id: int | None
    status: str
    active_count: int
    blank_count: int
    future_excluded: int
    max_deviation: float
    retracted_at: str | None
    reason: str
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize batch commit record."""
        return asdict(self)


@dataclass(frozen=True)
class ShieldedAnvilRecord:
    """Persisted record of an anvil channel down-weighted or quarantined by safety shield."""

    batch_key: str
    press_id: str
    anvil_axis: str
    oil_pressure_mpa: float
    delta_from_median_mpa: float
    action: str
    scale_factor: float
    reason: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize shielded anvil record."""
        return asdict(self)


@dataclass(frozen=True)
class LedgerSnapshot:
    """Compact summary of active recipe, checkpoint, and commit counters."""

    journal_mode: str
    active_recipe: SynthesisRecipe
    latest_checkpoint: AnvilCheckpoint
    committed_batches: int
    held_batches: int
    retracted_batches: int
    rolled_back_batches: int
    shielded_anvils_total: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize ledger health and version summary."""
        return {
            "journal_mode": self.journal_mode,
            "active_recipe": self.active_recipe.to_dict(),
            "latest_checkpoint": self.latest_checkpoint.to_dict(),
            "committed_batches": self.committed_batches,
            "held_batches": self.held_batches,
            "retracted_batches": self.retracted_batches,
            "rolled_back_batches": self.rolled_back_batches,
            "shielded_anvils_total": self.shielded_anvils_total,
        }
