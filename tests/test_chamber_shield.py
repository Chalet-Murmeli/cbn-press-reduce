"""Unit tests for asymmetric six-anvil overpressure detection and safety arbitration."""

from __future__ import annotations

import unittest

from cbn_press_reduce.cell_calibrate import CalibratedSample
from cbn_press_reduce.chamber_shield import ChamberShieldService
from cbn_press_reduce.cycle_ledger import SynthesisRecipe


def _cal_sample(
    axis: str,
    oil_mpa: float,
    seq: int = 0,
    weight: float = 1.0,
    is_blank: bool = False,
    cycle_ts: int = 1000,
) -> CalibratedSample:
    return CalibratedSample(
        sample_key=f"CBN-P01|{cycle_ts:012d}|{axis}|{seq:06d}",
        press_id="CBN-P01",
        anvil_axis=axis,
        cycle_ts=cycle_ts,
        oil_pressure_mpa=oil_mpa,
        features=(0.1, 0.2, 0.3, -0.1, 0.0),
        target_cell_gpa=5.2,
        effective_weight=0.0 if is_blank else weight,
        is_blank_slot=is_blank,
        recipe_id="cbn-std-6x",
        recipe_version=1,
    )


class TestChamberShield(unittest.TestCase):
    """Verify overpressure down-weighting, quarantine, blank masking, and axis asymmetry."""

    def setUp(self) -> None:
        self.svc = ChamberShieldService()
        self.recipe = SynthesisRecipe(
            recipe_id="cbn-std-6x",
            version=1,
            active=True,
            baseline_oil_mpa=78.0,
            overpressure_delta_mpa=12.0,
            max_safe_oil_mpa=110.0,
        )

    def test_nominal_pressure_accepted_with_full_weight(self) -> None:
        sample = _cal_sample("X+", 82.0, weight=0.8)
        adjusted, dec = self.svc.arbitrate_sample(sample, self.recipe)
        self.assertEqual(dec.action, "ACCEPT")
        self.assertEqual(dec.scale_factor, 1.0)
        self.assertAlmostEqual(adjusted.effective_weight, 0.8, places=12)

    def test_moderate_overpressure_deterministically_downweighted(self) -> None:
        # delta = 18.0 > 12.0, <= 24.0 => scale = 12/18 = 2/3
        sample = _cal_sample("Y+", 96.0, weight=0.9)
        adjusted, dec = self.svc.arbitrate_sample(sample, self.recipe)
        self.assertEqual(dec.action, "DOWNWEIGHT")
        self.assertAlmostEqual(dec.scale_factor, 12.0 / 18.0, places=12)
        self.assertAlmostEqual(adjusted.effective_weight, 0.6, places=12)

    def test_severe_overpressure_quarantined_to_zero_weight(self) -> None:
        sample = _cal_sample("Z+", 115.0, weight=1.0)
        adjusted, dec = self.svc.arbitrate_sample(sample, self.recipe)
        self.assertEqual(dec.action, "QUARANTINE")
        self.assertEqual(dec.scale_factor, 0.0)
        self.assertEqual(adjusted.effective_weight, 0.0)

    def test_blank_slot_preserved_as_blank_masked(self) -> None:
        blank = _cal_sample("X-", 250.0, is_blank=True)
        report = self.svc.evaluate_batch([blank], self.recipe, batch_key="b-blank")
        self.assertEqual(report.blank_masked_count, 1)
        self.assertEqual(report.quarantined_count, 0)
        self.assertEqual(len(report.ledger_records), 0)

    def test_six_anvil_asymmetry_audit_is_order_invariant(self) -> None:
        samples = [
            _cal_sample("X+", 78.0, seq=1),
            _cal_sample("X-", 78.5, seq=2),
            _cal_sample("Y+", 79.0, seq=3),
            _cal_sample("Y-", 77.5, seq=4),
            _cal_sample("Z+", 78.2, seq=5),
            _cal_sample("Z-", 98.0, seq=6),
            _cal_sample("X+", 500.0, seq=7, is_blank=True),
        ]
        prof_a = self.svc.audit_six_anvil_asymmetry(samples, self.recipe)
        prof_b = self.svc.audit_six_anvil_asymmetry(list(reversed(samples)), self.recipe)
        self.assertEqual(prof_a, prof_b)
        self.assertEqual(len(prof_a), 1)
        self.assertEqual(prof_a[0].asymmetric_axes, ("Z-",))
        self.assertEqual(prof_a[0].active_axes, 6)

    def test_ledger_records_order_independent_under_permutation(self) -> None:
        samples = [
            _cal_sample("Z+", 116.0, seq=1),
            _cal_sample("X+", 95.0, seq=2),
            _cal_sample("Y-", 79.0, seq=3),
        ]
        rep_a = self.svc.evaluate_batch(samples, self.recipe, batch_key="b-perm")
        rep_b = self.svc.evaluate_batch(list(reversed(samples)), self.recipe, batch_key="b-perm")
        self.assertEqual(rep_a.ledger_records, rep_b.ledger_records)
        self.assertEqual(rep_a.downweighted_count, 1)
        self.assertEqual(rep_a.quarantined_count, 1)


if __name__ == "__main__":
    unittest.main()
