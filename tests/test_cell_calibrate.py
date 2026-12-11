"""Unit tests for shift-invariant calibration, thermocouple fault isolation, and zero-variance guard."""

from __future__ import annotations

import math
import unittest

from cbn_press_reduce.anvil_ingest import AnvilReading
from cbn_press_reduce.cell_calibrate import CellCalibrateService
from cbn_press_reduce.cycle_ledger import CycleLedgerService, SynthesisRecipe


def _sample(
    seq_id: int,
    temp_k: float = 1650.0,
    oil: float = 78.0,
    power: float = 8.2,
    seal: float = 2.8,
    hold: float = 18.0,
    target: float = 5.2,
    is_blank: bool = False,
) -> AnvilReading:
    return AnvilReading(
        press_id="CBN-P01",
        anvil_axis="X+",
        oil_pressure_mpa=oil,
        heating_power_kw=power,
        cavity_temp_k=temp_k,
        pyrophyllite_seal_mm=seal,
        hold_minutes=hold,
        target_cell_gpa=target,
        sample_conf=1.0,
        is_blank_slot=is_blank,
        cycle_ts=1700000000 + seq_id,
        seq_id=seq_id,
    )


class TestCellCalibrate(unittest.TestCase):
    """Verify shift invariance, zero-variance channel protection, and sentinel isolation."""

    def setUp(self) -> None:
        self.ledger = CycleLedgerService(":memory:")
        self.svc = CellCalibrateService(ledger=self.ledger)

    def tearDown(self) -> None:
        self.ledger.close()

    def test_shift_invariant_stats_under_extreme_temperature_offset(self) -> None:
        base_offsets = [1.0, 2.0, 3.0, 4.0]
        normal_rows = [_sample(i, temp_k=1650.0 + d) for i, d in enumerate(base_offsets)]
        shifted_rows = [_sample(i, temp_k=1.0e9 + d) for i, d in enumerate(base_offsets)]

        normal_stat = next(
            s for s in self.svc.compute_shift_invariant_stats(normal_rows) if s.channel_name == "cavity_temp_k"
        )
        shifted_stat = next(
            s for s in self.svc.compute_shift_invariant_stats(shifted_rows) if s.channel_name == "cavity_temp_k"
        )
        self.assertAlmostEqual(normal_stat.variance, 1.25, places=12)
        self.assertAlmostEqual(shifted_stat.variance, 1.25, places=12)
        self.assertAlmostEqual(shifted_stat.std_dev, normal_stat.std_dev, places=12)

    def test_zero_variance_channel_emits_zero_without_nan(self) -> None:
        rows = [_sample(i, oil=80.0 + i, hold=20.0) for i in range(5)]
        z_map, stats = self.svc.normalize_dynamic_zscores(rows)
        hold_stat = next(s for s in stats if s.channel_name == "hold_minutes")
        self.assertTrue(hold_stat.zero_variance)
        self.assertEqual(hold_stat.std_dev, 0.0)
        for row in rows:
            z_vec = z_map[row.sample_key]
            self.assertTrue(all(math.isfinite(v) for v in z_vec))
            self.assertEqual(z_vec[4], 0.0)

    def test_broken_thermocouple_and_non_finite_sentinels_isolated(self) -> None:
        rows = [
            _sample(1, temp_k=1680.0),
            _sample(2, temp_k=-999.0),
            _sample(3, temp_k=float("nan")),
            _sample(4, temp_k=0.0),
            _sample(5, oil=-5.0),
        ]
        result = self.svc.calibrate_batch(rows)
        self.assertEqual(result.active_count, 1)
        self.assertEqual(len(result.faults), 4)
        reasons = {f.reason for f in result.faults}
        self.assertIn("broken_thermocouple_sentinel", reasons)
        self.assertIn("non_finite_sensor_reading", reasons)
        self.assertIn("non_positive_kelvin_temperature", reasons)
        self.assertIn("negative_hydraulic_pressure", reasons)

    def test_blank_slot_excluded_from_stats_and_zero_weighted(self) -> None:
        rows = [
            _sample(1, temp_k=1640.0),
            _sample(2, temp_k=1660.0),
            _sample(3, temp_k=1.0e8, oil=9.9e7, is_blank=True),
        ]
        result = self.svc.calibrate_batch(rows)
        temp_stat = next(s for s in result.channel_stats if s.channel_name == "cavity_temp_k")
        self.assertEqual(temp_stat.active_count, 2)
        self.assertAlmostEqual(temp_stat.mean, 1650.0, places=12)
        blank = [s for s in result.samples if s.is_blank_slot][0]
        self.assertEqual(blank.effective_weight, 0.0)
        self.assertEqual(blank.features, (0.0, 0.0, 0.0, 0.0, 0.0))

    def test_reads_active_recipe_policy_from_cycle_ledger(self) -> None:
        self.ledger.publish_recipe(
            expected_version=1,
            updates={"baseline_oil_mpa": 85.0, "scale_oil_mpa": 5.0},
        )
        result = self.svc.calibrate_batch([_sample(1, oil=90.0)])
        self.assertEqual(result.recipe_version, 2)
        self.assertAlmostEqual(result.samples[0].features[0], 1.0, places=12)

    def test_zero_scale_recipe_channel_protected(self) -> None:
        zero_scale_recipe = SynthesisRecipe(
            recipe_id="cbn-const",
            version=1,
            active=True,
            scale_hold_min=0.0,
        )
        result = self.svc.calibrate_batch([_sample(1, hold=35.0)], recipe=zero_scale_recipe)
        self.assertIn("hold_minutes", result.zero_variance_channels)
        self.assertEqual(result.samples[0].features[4], 0.0)


if __name__ == "__main__":
    unittest.main()
