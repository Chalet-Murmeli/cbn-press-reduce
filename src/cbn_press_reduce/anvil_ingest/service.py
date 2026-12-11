"""Six-anvil press shard ingestion, blank-slot masking, and cutoff filtering."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Iterable, Sequence

from cbn_press_reduce.anvil_ingest.contracts import (
    ANVIL_AXES,
    ANVIL_AXIS_SET,
    AnvilReading,
    AxisCoverageReport,
    CrossSectionCoverage,
    IngestPolicy,
    IngestReport,
    PressShardFrame,
)


class AnvilIngestService:
    """Ingests six-anvil cubic press sensor records into clean micro-batch frames."""

    def __init__(self, default_policy: IngestPolicy | None = None) -> None:
        self._default_policy = default_policy or IngestPolicy()

    def validate_axis(self, axis: str) -> bool:
        """Verify that an anvil axis label belongs to the six-anvil orthogonal set."""
        return axis in ANVIL_AXIS_SET

    def normalize_reading(self, reading: AnvilReading, policy: IngestPolicy) -> AnvilReading:
        """Enforce blank-slot zero-weight masking and confidence bounds without mutation."""
        if reading.is_blank_slot:
            return AnvilReading(
                press_id=reading.press_id.strip(),
                anvil_axis=reading.anvil_axis,
                oil_pressure_mpa=0.0,
                heating_power_kw=0.0,
                cavity_temp_k=0.0,
                pyrophyllite_seal_mm=0.0,
                hold_minutes=0.0,
                target_cell_gpa=0.0,
                sample_conf=0.0,
                is_blank_slot=True,
                cycle_ts=reading.cycle_ts,
                seq_id=reading.seq_id,
            )

        raw_conf = reading.sample_conf
        if not math.isfinite(raw_conf):
            bounded_conf = 0.0
        else:
            bounded_conf = min(max(raw_conf, policy.min_confidence), policy.max_confidence)

        return AnvilReading(
            press_id=reading.press_id.strip(),
            anvil_axis=reading.anvil_axis,
            oil_pressure_mpa=reading.oil_pressure_mpa,
            heating_power_kw=reading.heating_power_kw,
            cavity_temp_k=reading.cavity_temp_k,
            pyrophyllite_seal_mm=reading.pyrophyllite_seal_mm,
            hold_minutes=reading.hold_minutes,
            target_cell_gpa=reading.target_cell_gpa,
            sample_conf=bounded_conf,
            is_blank_slot=False,
            cycle_ts=reading.cycle_ts,
            seq_id=reading.seq_id,
        )

    def parse_raw_records(self, records: Sequence[dict[str, object]]) -> list[AnvilReading]:
        """Convert wire-format JSON dictionaries into typed AnvilReading instances."""
        parsed: list[AnvilReading] = []
        for idx, item in enumerate(records):
            if "press_id" not in item or "anvil_axis" not in item:
                raise ValueError(f"Record at index {idx} missing press_id or anvil_axis")
            payload = dict(item)
            if "seq_id" not in payload:
                payload["seq_id"] = idx
            parsed.append(AnvilReading.from_dict(payload))
        return parsed

    def ingest(
        self,
        readings: Iterable[AnvilReading],
        policy: IngestPolicy | None = None,
    ) -> IngestReport:
        """Filter future windows, mask blank slots, deduplicate keys, and frame batches."""
        active_policy = policy or self._default_policy
        if active_policy.micro_batch_size <= 0:
            raise ValueError("micro_batch_size must be a positive integer")

        raw_list = list(readings)
        accepted: list[AnvilReading] = []
        seen_keys: set[str] = set()
        axis_counts: dict[str, int] = {axis: 0 for axis in ANVIL_AXES}

        future_excluded = 0
        invalid_axis = 0
        duplicate_dropped = 0
        blank_masked = 0
        active_count = 0

        for item in raw_list:
            if not item.press_id or not item.press_id.strip():
                invalid_axis += 1
                continue
            if not self.validate_axis(item.anvil_axis):
                invalid_axis += 1
                continue
            if active_policy.cutoff_ts is not None and item.cycle_ts > active_policy.cutoff_ts:
                future_excluded += 1
                continue

            cleaned = self.normalize_reading(item, active_policy)
            key = cleaned.sample_key
            if active_policy.deduplicate_keys and not cleaned.is_blank_slot:
                if key in seen_keys:
                    duplicate_dropped += 1
                    continue
                seen_keys.add(key)

            if cleaned.is_blank_slot:
                blank_masked += 1
            else:
                active_count += 1
                axis_counts[cleaned.anvil_axis] += 1
            accepted.append(cleaned)

        if active_policy.canonical_sort:
            accepted.sort(key=lambda r: (r.is_blank_slot, r.sample_key))

        frames = self.frame_micro_batches(accepted, active_policy.micro_batch_size)
        return IngestReport(
            frames=frames,
            accepted_readings=tuple(accepted),
            total_input=len(raw_list),
            active_count=active_count,
            blank_masked_count=blank_masked,
            future_excluded_count=future_excluded,
            invalid_axis_count=invalid_axis,
            duplicate_dropped_count=duplicate_dropped,
            axis_counts=axis_counts,
            cutoff_ts=active_policy.cutoff_ts,
        )

    def frame_micro_batches(
        self,
        readings: Sequence[AnvilReading],
        micro_batch_size: int,
    ) -> tuple[PressShardFrame, ...]:
        """Slice accepted readings into fixed-ceiling micro-batch shard frames."""
        if micro_batch_size <= 0:
            raise ValueError("micro_batch_size must be positive")
        if not readings:
            return ()

        frames: list[PressShardFrame] = []
        for frame_idx, start in enumerate(range(0, len(readings), micro_batch_size)):
            chunk = tuple(readings[start : start + micro_batch_size])
            active_in_chunk = sum(1 for r in chunk if not r.is_blank_slot)
            blank_in_chunk = len(chunk) - active_in_chunk
            axes = tuple(sorted({r.anvil_axis for r in chunk if not r.is_blank_slot}))
            frames.append(
                PressShardFrame(
                    frame_index=frame_idx,
                    readings=chunk,
                    active_count=active_in_chunk,
                    blank_count=blank_in_chunk,
                    axes_present=axes,
                )
            )
        return tuple(frames)

    def partition_by_axis(
        self,
        readings: Sequence[AnvilReading],
    ) -> dict[str, tuple[AnvilReading, ...]]:
        """Partition non-blank readings by orthogonal six-anvil axis for sharded replay."""
        buckets: dict[str, list[AnvilReading]] = {axis: [] for axis in ANVIL_AXES}
        for item in readings:
            if item.is_blank_slot:
                continue
            if item.anvil_axis in buckets:
                buckets[item.anvil_axis].append(item)
        return {axis: tuple(items) for axis, items in buckets.items() if items}

    def coverage_ratio(self, report: IngestReport) -> float:
        """Compute fraction of the six orthogonal anvil axes represented by active data."""
        covered = sum(1 for axis in ANVIL_AXES if report.axis_counts.get(axis, 0) > 0)
        return covered / float(len(ANVIL_AXES))

    @staticmethod
    def _has_measured_oil(reading: AnvilReading) -> bool:
        """True when a reading carries a finite, physically plausible hydraulic measurement."""
        return (
            not reading.is_blank_slot
            and isinstance(reading.oil_pressure_mpa, (int, float))
            and math.isfinite(float(reading.oil_pressure_mpa))
            and float(reading.oil_pressure_mpa) > 0.0
        )

    def assess_axis_coverage(
        self,
        readings: Iterable[AnvilReading],
        *,
        min_distinct_axes: int = len(ANVIL_AXES),
        min_axes_per_cross_section: int = 0,
    ) -> AxisCoverageReport:
        """Assess six-anvil evidence completeness at batch and ``(press_id, cycle_ts)`` level.

        Reported axes count every accepted channel label (including PLC blank placeholders);
        measured axes additionally require a finite positive oil-pressure observation, so a
        broken thermocouple never removes the hydraulic eccentric-load support.
        """
        rows = list(readings)
        groups: dict[tuple[str, int], list[AnvilReading]] = defaultdict(list)
        reported_global: set[str] = set()
        measured_global: set[str] = set()
        blank_readings = 0
        active_readings = 0

        for item in rows:
            if not item.press_id or not item.press_id.strip() or item.anvil_axis not in ANVIL_AXIS_SET:
                continue
            if item.is_blank_slot:
                blank_readings += 1
            else:
                active_readings += 1
            reported_global.add(item.anvil_axis)
            if self._has_measured_oil(item):
                measured_global.add(item.anvil_axis)
            groups[(item.press_id.strip(), int(item.cycle_ts))].append(item)

        sections: list[CrossSectionCoverage] = []
        missing_axis_slots = 0
        for press_id, cycle_ts in sorted(groups):
            group_rows = groups[(press_id, cycle_ts)]
            reported_axes = tuple(a for a in ANVIL_AXES if any(r.anvil_axis == a for r in group_rows))
            measured_axes = tuple(
                a for a in ANVIL_AXES
                if any(r.anvil_axis == a and self._has_measured_oil(r) for r in group_rows)
            )
            missing_reported = tuple(a for a in ANVIL_AXES if a not in reported_axes)
            missing_measured = tuple(a for a in ANVIL_AXES if a not in measured_axes)
            missing_axis_slots += len(missing_reported)
            sections.append(
                CrossSectionCoverage(
                    press_id=press_id,
                    cycle_ts=cycle_ts,
                    reported_axes=reported_axes,
                    measured_axes=measured_axes,
                    missing_reported_axes=missing_reported,
                    missing_measured_axes=missing_measured,
                    reported_count=len(reported_axes),
                    measured_count=len(measured_axes),
                    complete=len(reported_axes) == len(ANVIL_AXES),
                )
            )

        distinct_reported = tuple(a for a in ANVIL_AXES if a in reported_global)
        distinct_measured = tuple(a for a in ANVIL_AXES if a in measured_global)
        blocking: list[str] = []
        if len(distinct_reported) < min_distinct_axes:
            missing_global = tuple(a for a in ANVIL_AXES if a not in reported_global)
            blocking.append(
                f"missing_anvil_axes(observed={len(distinct_reported)}/{len(ANVIL_AXES)},"
                f"missing={','.join(missing_global) if missing_global else 'none'})"
            )
        if min_axes_per_cross_section > 0:
            deficient = [
                section for section in sections
                if section.measured_count < min_axes_per_cross_section
            ]
            if deficient:
                blocking.append(
                    "insufficient_cross_section_axes("
                    f"{len(deficient)}/{len(sections)} sections below {min_axes_per_cross_section} measured axes)"
                )

        return AxisCoverageReport(
            total_readings=len(rows),
            active_readings=active_readings,
            blank_readings=blank_readings,
            distinct_reported_axes=distinct_reported,
            distinct_measured_axes=distinct_measured,
            reported_axis_count=len(distinct_reported),
            measured_axis_count=len(distinct_measured),
            coverage_ratio=len(distinct_reported) / float(len(ANVIL_AXES)),
            cross_sections=tuple(sections),
            cross_section_count=len(sections),
            complete_cross_section_count=sum(1 for s in sections if s.complete),
            incomplete_cross_section_count=sum(1 for s in sections if not s.complete),
            missing_axis_slots=missing_axis_slots,
            min_distinct_axes=min_distinct_axes,
            min_axes_per_cross_section=min_axes_per_cross_section,
            sufficient_for_calibration=not blocking,
            blocking_reasons=tuple(blocking),
        )
