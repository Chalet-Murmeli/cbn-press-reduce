"""Unit tests for six-anvil press shard ingestion, masking, and window cutoff."""

from __future__ import annotations

import unittest

from cbn_press_reduce.anvil_ingest import (
    ANVIL_AXES,
    AnvilIngestService,
    AnvilReading,
    IngestPolicy,
)


def _reading(
    axis: str = "X+",
    cycle_ts: int = 1000,
    seq_id: int = 0,
    is_blank: bool = False,
    oil: float = 78.0,
    conf: float = 0.9,
    press_id: str = "CBN-P01",
) -> AnvilReading:
    return AnvilReading(
        press_id=press_id,
        anvil_axis=axis,
        oil_pressure_mpa=oil,
        heating_power_kw=8.2,
        cavity_temp_k=1650.0,
        pyrophyllite_seal_mm=2.8,
        hold_minutes=18.0,
        target_cell_gpa=5.2,
        sample_conf=conf,
        is_blank_slot=is_blank,
        cycle_ts=cycle_ts,
        seq_id=seq_id,
    )


class TestAnvilIngest(unittest.TestCase):
    """Verify ingestion validation, blank-slot zeroing, and future cutoff exclusion."""

    def setUp(self) -> None:
        self.svc = AnvilIngestService()

    def test_six_axis_framing_and_coverage(self) -> None:
        rows = [_reading(axis=ax, seq_id=i) for i, ax in enumerate(ANVIL_AXES)]
        report = self.svc.ingest(rows, policy=IngestPolicy(micro_batch_size=2))
        self.assertEqual(report.active_count, 6)
        self.assertEqual(len(report.frames), 3)
        self.assertAlmostEqual(self.svc.coverage_ratio(report), 1.0)

    def test_blank_slot_masked_to_zero_contribution(self) -> None:
        rows = [
            _reading(axis="X+", seq_id=1, is_blank=False, oil=81.0, conf=0.8),
            _reading(axis="X-", seq_id=2, is_blank=True, oil=9.9e7, conf=1.0),
        ]
        report = self.svc.ingest(rows, policy=IngestPolicy(micro_batch_size=4))
        self.assertEqual(report.active_count, 1)
        self.assertEqual(report.blank_masked_count, 1)
        blank_row = [r for r in report.accepted_readings if r.is_blank_slot][0]
        self.assertEqual(blank_row.sample_conf, 0.0)
        self.assertEqual(blank_row.oil_pressure_mpa, 0.0)
        self.assertEqual(blank_row.target_cell_gpa, 0.0)

    def test_future_synthesis_window_strictly_excluded(self) -> None:
        rows = [
            _reading(axis="X+", cycle_ts=1000, seq_id=1),
            _reading(axis="Y+", cycle_ts=1050, seq_id=2),
            _reading(axis="Z+", cycle_ts=1051, seq_id=3),
            _reading(axis="Z-", cycle_ts=2000, seq_id=4),
        ]
        report = self.svc.ingest(rows, policy=IngestPolicy(cutoff_ts=1050, micro_batch_size=4))
        self.assertEqual(report.active_count, 2)
        self.assertEqual(report.future_excluded_count, 2)
        self.assertTrue(all(r.cycle_ts <= 1050 for r in report.accepted_readings))

    def test_invalid_axis_and_duplicate_key_filtering(self) -> None:
        rows = [
            _reading(axis="X+", cycle_ts=1000, seq_id=1),
            _reading(axis="X+", cycle_ts=1000, seq_id=1),
            _reading(axis="W+", cycle_ts=1000, seq_id=2),
            _reading(axis="Y-", cycle_ts=1000, seq_id=3, press_id=""),
        ]
        report = self.svc.ingest(rows, policy=IngestPolicy(deduplicate_keys=True))
        self.assertEqual(report.active_count, 1)
        self.assertEqual(report.duplicate_dropped_count, 1)
        self.assertEqual(report.invalid_axis_count, 2)

    def test_confidence_clamping_and_non_finite_guard(self) -> None:
        rows = [
            _reading(axis="X+", seq_id=1, conf=1.7),
            _reading(axis="Y+", seq_id=2, conf=-0.4),
            _reading(axis="Z+", seq_id=3, conf=float("nan")),
        ]
        report = self.svc.ingest(rows, policy=IngestPolicy(min_confidence=0.0, max_confidence=1.0))
        confs = [r.sample_conf for r in report.accepted_readings]
        self.assertEqual(confs, [1.0, 0.0, 0.0])

    def test_axis_partition_and_parse_raw_records(self) -> None:
        raw = [
            _reading(axis="X+", seq_id=1).to_dict(),
            _reading(axis="Z-", seq_id=2).to_dict(),
            _reading(axis="Z-", seq_id=3, is_blank=True).to_dict(),
        ]
        parsed = self.svc.parse_raw_records(raw)
        buckets = self.svc.partition_by_axis(parsed)
        self.assertEqual(set(buckets.keys()), {"X+", "Z-"})
        self.assertEqual(len(buckets["Z-"]), 1)


if __name__ == "__main__":
    unittest.main()
