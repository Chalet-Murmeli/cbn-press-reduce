"""Public data contracts for six-anvil cubic press shard ingestion."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

ANVIL_AXES: tuple[str, ...] = ("X+", "X-", "Y+", "Y-", "Z+", "Z-")
ANVIL_AXIS_SET: frozenset[str] = frozenset(ANVIL_AXES)
FEATURE_NAMES: tuple[str, ...] = (
    "oil_pressure_mpa",
    "heating_power_kw",
    "cavity_temp_k",
    "pyrophyllite_seal_mm",
    "hold_minutes",
)


@dataclass(frozen=True)
class AnvilReading:
    """Single sensor sample emitted by one anvil channel of a six-anvil press."""

    press_id: str
    anvil_axis: str
    oil_pressure_mpa: float
    heating_power_kw: float
    cavity_temp_k: float
    pyrophyllite_seal_mm: float
    hold_minutes: float
    target_cell_gpa: float
    sample_conf: float
    is_blank_slot: bool
    cycle_ts: int
    seq_id: int = 0

    @property
    def sample_key(self) -> str:
        """Canonical deterministic sample key independent of arrival ordering."""
        return f"{self.press_id}|{self.cycle_ts:012d}|{self.anvil_axis}|{self.seq_id:06d}"

    def raw_feature_tuple(self) -> tuple[float, float, float, float, float]:
        """Return ordered raw physical measurements matching FEATURE_NAMES."""
        return (
            self.oil_pressure_mpa,
            self.heating_power_kw,
            self.cavity_temp_k,
            self.pyrophyllite_seal_mm,
            self.hold_minutes,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize reading into JSON-compatible mapping."""
        data = asdict(self)
        data["sample_key"] = self.sample_key
        return data

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> AnvilReading:
        """Construct an AnvilReading from a parsed JSON mapping."""
        return cls(
            press_id=str(payload["press_id"]),
            anvil_axis=str(payload["anvil_axis"]),
            oil_pressure_mpa=float(payload["oil_pressure_mpa"]),
            heating_power_kw=float(payload["heating_power_kw"]),
            cavity_temp_k=float(payload["cavity_temp_k"]),
            pyrophyllite_seal_mm=float(payload["pyrophyllite_seal_mm"]),
            hold_minutes=float(payload["hold_minutes"]),
            target_cell_gpa=float(payload["target_cell_gpa"]),
            sample_conf=float(payload.get("sample_conf", 1.0)),
            is_blank_slot=bool(payload.get("is_blank_slot", False)),
            cycle_ts=int(payload["cycle_ts"]),
            seq_id=int(payload.get("seq_id", 0)),
        )


@dataclass(frozen=True)
class IngestPolicy:
    """Filtering and framing policy for six-anvil synthesis shard ingestion."""

    cutoff_ts: int | None = None
    micro_batch_size: int = 16
    min_confidence: float = 0.0
    max_confidence: float = 1.0
    deduplicate_keys: bool = True
    canonical_sort: bool = False


@dataclass(frozen=True)
class PressShardFrame:
    """Single framed micro-batch of masked and validated anvil readings."""

    frame_index: int
    readings: tuple[AnvilReading, ...]
    active_count: int
    blank_count: int
    axes_present: tuple[str, ...]


@dataclass(frozen=True)
class IngestReport:
    """Structured outcome of ingesting and framing raw six-anvil readings."""

    frames: tuple[PressShardFrame, ...]
    accepted_readings: tuple[AnvilReading, ...]
    total_input: int
    active_count: int
    blank_masked_count: int
    future_excluded_count: int
    invalid_axis_count: int
    duplicate_dropped_count: int
    axis_counts: dict[str, int]
    cutoff_ts: int | None

    def to_dict(self) -> dict[str, Any]:
        """Serialize ingestion summary without duplicating full sample payloads."""
        return {
            "frame_count": len(self.frames),
            "total_input": self.total_input,
            "active_count": self.active_count,
            "blank_masked_count": self.blank_masked_count,
            "future_excluded_count": self.future_excluded_count,
            "invalid_axis_count": self.invalid_axis_count,
            "duplicate_dropped_count": self.duplicate_dropped_count,
            "axis_counts": dict(self.axis_counts),
            "cutoff_ts": self.cutoff_ts,
        }


@dataclass(frozen=True)
class CrossSectionCoverage:
    """Axis presence snapshot for one six-anvil chamber cross-section ``(press_id, cycle_ts)``."""

    press_id: str
    cycle_ts: int
    reported_axes: tuple[str, ...]
    measured_axes: tuple[str, ...]
    missing_reported_axes: tuple[str, ...]
    missing_measured_axes: tuple[str, ...]
    reported_count: int
    measured_count: int
    complete: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize one cross-section coverage snapshot."""
        return {
            "press_id": self.press_id,
            "cycle_ts": self.cycle_ts,
            "reported_axes": list(self.reported_axes),
            "measured_axes": list(self.measured_axes),
            "missing_reported_axes": list(self.missing_reported_axes),
            "missing_measured_axes": list(self.missing_measured_axes),
            "reported_count": self.reported_count,
            "measured_count": self.measured_count,
            "complete": self.complete,
        }


@dataclass(frozen=True)
class AxisCoverageReport:
    """Batch-level six-axis evidence coverage used to gate calibration weight updates."""

    total_readings: int
    active_readings: int
    blank_readings: int
    distinct_reported_axes: tuple[str, ...]
    distinct_measured_axes: tuple[str, ...]
    reported_axis_count: int
    measured_axis_count: int
    coverage_ratio: float
    cross_sections: tuple[CrossSectionCoverage, ...]
    cross_section_count: int
    complete_cross_section_count: int
    incomplete_cross_section_count: int
    missing_axis_slots: int
    min_distinct_axes: int
    min_axes_per_cross_section: int
    sufficient_for_calibration: bool
    blocking_reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize axis coverage telemetry for API/CLI diagnostics."""
        return {
            "total_readings": self.total_readings,
            "active_readings": self.active_readings,
            "blank_readings": self.blank_readings,
            "distinct_reported_axes": list(self.distinct_reported_axes),
            "distinct_measured_axes": list(self.distinct_measured_axes),
            "reported_axis_count": self.reported_axis_count,
            "measured_axis_count": self.measured_axis_count,
            "coverage_ratio": round(self.coverage_ratio, 12),
            "cross_section_count": self.cross_section_count,
            "complete_cross_section_count": self.complete_cross_section_count,
            "incomplete_cross_section_count": self.incomplete_cross_section_count,
            "missing_axis_slots": self.missing_axis_slots,
            "min_distinct_axes": self.min_distinct_axes,
            "min_axes_per_cross_section": self.min_axes_per_cross_section,
            "sufficient_for_calibration": self.sufficient_for_calibration,
            "blocking_reasons": list(self.blocking_reasons),
            "cross_sections": [section.to_dict() for section in self.cross_sections],
        }
