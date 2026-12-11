"""Data contracts for six-anvil chamber overpressure safety arbitration."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from cbn_press_reduce.cell_calibrate.contracts import CalibratedSample
from cbn_press_reduce.cycle_ledger.contracts import ShieldedAnvilRecord


@dataclass(frozen=True)
class ShieldPolicy:
    """Arbitration thresholds for hydraulic overpressure and axis imbalance."""

    quarantine_multiplier: float = 2.0
    min_downweight_scale: float = 0.05
    min_axes_for_asymmetry: int = 3


@dataclass(frozen=True)
class AnvilShieldDecision:
    """Safety verdict for an individual calibrated six-anvil sample."""

    sample_key: str
    press_id: str
    anvil_axis: str
    oil_pressure_mpa: float
    reference_mpa: float
    delta_mpa: float
    action: str
    scale_factor: float
    reason: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize single anvil arbitration decision."""
        return asdict(self)


@dataclass(frozen=True)
class AxisPressureProfile:
    """Six-anvil cross-axis pressure dispersion snapshot for one synthesis cycle."""

    press_id: str
    cycle_ts: int
    active_axes: int
    median_oil_mpa: float
    max_delta_mpa: float
    asymmetric_axes: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize six-anvil symmetry telemetry."""
        data = asdict(self)
        data["asymmetric_axes"] = list(self.asymmetric_axes)
        return data


@dataclass(frozen=True)
class ChamberShieldReport:
    """Aggregate output of safety shielding over a calibrated micro-batch."""

    shielded_samples: tuple[CalibratedSample, ...]
    decisions: tuple[AnvilShieldDecision, ...]
    ledger_records: tuple[ShieldedAnvilRecord, ...]
    accepted_count: int
    downweighted_count: int
    quarantined_count: int
    blank_masked_count: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize chamber shield arbitration summary."""
        return {
            "accepted_count": self.accepted_count,
            "downweighted_count": self.downweighted_count,
            "quarantined_count": self.quarantined_count,
            "blank_masked_count": self.blank_masked_count,
            "shielded_record_count": len(self.ledger_records),
        }
