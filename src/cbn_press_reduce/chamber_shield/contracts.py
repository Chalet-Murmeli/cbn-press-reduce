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
    # Minimum measured axes in a cross-section before eccentric evidence is emitted.
    eccentric_min_axes: int = 2
    # When True, sections with fewer than six measured axes are still reported as partial
    # evidence (maintenance view) but never treated as a complete six-anvil cross-section.
    require_full_section_for_eccentric: bool = False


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
class EccentricLoadEvidence:
    """Measured cross-axis eccentric-load (偏载) evidence for one anvil in one cycle.

    ``delta_from_median_mpa`` is always the deviation from the *measured* exact median oil
    pressure of the same ``(press_id, cycle_ts)`` cross-section -- never the recipe baseline
    offset -- so reconciliation values match what the sensors actually reported.
    """

    batch_key: str
    press_id: str
    cycle_ts: int
    anvil_axis: str
    sample_key: str
    oil_pressure_mpa: float
    median_oil_mpa: float
    delta_from_median_mpa: float
    active_axes: int
    expected_axes: int
    missing_axes: tuple[str, ...]
    measured_support: bool
    eccentric: bool
    action: str
    scale_factor: float
    reason: str
    evidence_status: str

    @property
    def eccentric_delta_mpa(self) -> float:
        """Alias for the true measured eccentric deviation."""
        return self.delta_from_median_mpa

    def to_dict(self) -> dict[str, Any]:
        """Serialize eccentric evidence for HTTP/CLI and ledger reconciliation."""
        data = asdict(self)
        data["missing_axes"] = list(self.missing_axes)
        data["eccentric_delta_mpa"] = self.delta_from_median_mpa
        return data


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


@dataclass(frozen=True)
class EccentricLoadReport:
    """Order-invariant measured eccentric-load analysis over raw six-anvil readings."""

    batch_key: str
    evidences: tuple[EccentricLoadEvidence, ...]
    profiles: tuple[AxisPressureProfile, ...]
    ledger_records: tuple[ShieldedAnvilRecord, ...]
    cross_section_count: int
    full_section_count: int
    partial_section_count: int
    supported_evidence_count: int
    eccentric_axis_count: int
    downweighted_count: int
    quarantined_count: int
    max_delta_mpa: float

    def to_dict(self, *, include_evidence: bool = True) -> dict[str, Any]:
        """Serialize eccentric-load summary and, optionally, every evidence row."""
        data: dict[str, Any] = {
            "batch_key": self.batch_key,
            "cross_section_count": self.cross_section_count,
            "full_section_count": self.full_section_count,
            "partial_section_count": self.partial_section_count,
            "supported_evidence_count": self.supported_evidence_count,
            "eccentric_axis_count": self.eccentric_axis_count,
            "downweighted_count": self.downweighted_count,
            "quarantined_count": self.quarantined_count,
            "max_delta_mpa": self.max_delta_mpa,
            "ledger_record_count": len(self.ledger_records),
            "profiles": [profile.to_dict() for profile in self.profiles],
        }
        if include_evidence:
            data["evidences"] = [item.to_dict() for item in self.evidences]
            data["ledger_records"] = [record.to_dict() for record in self.ledger_records]
        return data
