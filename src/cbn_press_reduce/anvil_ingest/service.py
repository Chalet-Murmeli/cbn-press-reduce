"""Six-anvil press shard ingestion, blank-slot masking, and cutoff filtering."""

from __future__ import annotations

import math
from typing import Iterable, Sequence

from cbn_press_reduce.anvil_ingest.contracts import (
    ANVIL_AXES,
    ANVIL_AXIS_SET,
    AnvilReading,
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
