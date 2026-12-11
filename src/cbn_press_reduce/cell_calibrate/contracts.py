"""Data contracts for cavity temperature/pressure calibration and fault telemetry."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class CalibratedSample:
    """Normalized six-anvil sample pinned to an immutable synthesis recipe version."""

    sample_key: str
    press_id: str
    anvil_axis: str
    cycle_ts: int
    oil_pressure_mpa: float
    features: tuple[float, float, float, float, float]
    target_cell_gpa: float
    effective_weight: float
    is_blank_slot: bool
    recipe_id: str
    recipe_version: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize calibrated sample for diagnostics."""
        data = asdict(self)
        data["features"] = list(self.features)
        return data


@dataclass(frozen=True)
class ThermocoupleFault:
    """Isolated faulty sensor reading (broken thermocouple or non-finite sentinel)."""

    sample_key: str
    press_id: str
    anvil_axis: str
    fault_channel: str
    observed_value: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize thermocouple fault record."""
        return asdict(self)


@dataclass(frozen=True)
class ChannelStats:
    """Shift-invariant channel summary computed strictly over valid non-blank samples."""

    channel_name: str
    active_count: int
    anchor: float
    mean: float
    variance: float
    std_dev: float
    zero_variance: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize shift-invariant channel statistics."""
        return asdict(self)


@dataclass(frozen=True)
class CalibrationBatchResult:
    """Output of calibrating a sequence of anvil readings against a recipe version."""

    recipe_id: str
    recipe_version: int
    samples: tuple[CalibratedSample, ...]
    faults: tuple[ThermocoupleFault, ...]
    channel_stats: tuple[ChannelStats, ...]
    active_count: int
    blank_count: int
    zero_variance_channels: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize calibration summary."""
        return {
            "recipe_id": self.recipe_id,
            "recipe_version": self.recipe_version,
            "active_count": self.active_count,
            "blank_count": self.blank_count,
            "fault_count": len(self.faults),
            "zero_variance_channels": list(self.zero_variance_channels),
            "channel_stats": [s.to_dict() for s in self.channel_stats],
        }
