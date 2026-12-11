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
