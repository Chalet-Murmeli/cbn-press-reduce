"""Unit tests for pre/post-commit verification, parity telemetry, and anomalous batch hold."""

from __future__ import annotations

import unittest

from cbn_press_reduce.anvil_fuzz import AnvilFuzzService, SyntheticChamberConfig
from cbn_press_reduce.cycle_ledger import CycleLedgerService, RecipeMismatchError
from cbn_press_reduce.press_verify import PressVerifyService, VerifyPolicy


class TestPressVerify(unittest.TestCase):
    """Verify end-to-end commit parity, anomalous holds, idempotency, and audit summaries."""

    def setUp(self) -> None:
        self.ledger = CycleLedgerService(":memory:")
        self.verify = PressVerifyService(ledger=self.ledger)
        self.fuzz = AnvilFuzzService()

    def tearDown(self) -> None:
        self.ledger.close()

    def test_clean_batch_commits_with_zero_parity_deviation_and_valid_checksum(self) -> None:
        readings = self.fuzz.generate_synthetic_readings(
            SyntheticChamberConfig(sample_count=48, seed=701, blank_ratio=0.1, future_ratio=0.05)
        )
        res = self.verify.run_synthesis_batch(
            readings=readings,
            batch_key="verify-clean-01",
            cutoff_ts=1_735_689_600 + 3600,
            micro_batch_size=6,
        )
        self.assertEqual(res.status, "COMMITTED")
        self.assertFalse(res.idempotent_replay)
        self.assertEqual(res.parity.max_abs_diff, 0.0)
        self.assertTrue(res.parity.within_tolerance)
        self.assertTrue(res.parity.checksum_verified)
        self.assertGreater(res.future_excluded, 0)

    def test_parity_deviation_above_tolerance_holds_batch_without_mutating_weights(self) -> None:
        before = self.ledger.get_latest_checkpoint()
        readings = self.fuzz.generate_synthetic_readings(
            SyntheticChamberConfig(sample_count=24, seed=702)
        )
        res = self.verify.run_synthesis_batch(
            readings=readings,
            batch_key="verify-hold-parity",
            micro_batch_size=4,
            simulated_deviation=1e-4,
        )
        after = self.ledger.get_latest_checkpoint()
        self.assertEqual(res.status, "HELD")
        self.assertTrue(res.parity.hold_triggered)
        self.assertIn("parity_deviation_exceeded", res.parity.hold_reason)
        self.assertEqual(before.weights, after.weights)
        self.assertEqual(before.ckpt_id, after.ckpt_id)

    def test_high_thermocouple_fault_ratio_triggers_safety_hold(self) -> None:
        before = self.ledger.get_latest_checkpoint()
        readings = self.fuzz.generate_synthetic_readings(
            SyntheticChamberConfig(sample_count=30, seed=703, fault_ratio=0.80)
        )
        res = self.verify.run_synthesis_batch(
            readings=readings,
            batch_key="verify-hold-faults",
            micro_batch_size=5,
        )
        self.assertEqual(res.status, "HELD")
        self.assertIn("thermocouple_fault_ratio_exceeded", res.parity.hold_reason)
        self.assertEqual(self.ledger.get_latest_checkpoint().ckpt_id, before.ckpt_id)

    def test_high_overpressure_quarantine_ratio_triggers_hold(self) -> None:
        strict_verify = PressVerifyService(
            ledger=self.ledger,
            policy=VerifyPolicy(max_quarantine_ratio=0.30),
        )
        readings = self.fuzz.generate_synthetic_readings(
            SyntheticChamberConfig(sample_count=30, seed=704, overpressure_ratio=0.75)
        )
        res = strict_verify.run_synthesis_batch(
            readings=readings,
            batch_key="verify-hold-overpress",
            micro_batch_size=5,
        )
        self.assertEqual(res.status, "HELD")
        self.assertIn("overpressure_quarantine_ratio_exceeded", res.parity.hold_reason)

    def test_duplicate_batch_key_replays_idempotently_and_stale_recipe_fails(self) -> None:
        readings = self.fuzz.generate_synthetic_readings(
            SyntheticChamberConfig(sample_count=24, seed=705)
        )
        first = self.verify.run_synthesis_batch(readings, batch_key="verify-idem-01")
        second = self.verify.run_synthesis_batch(readings, batch_key="verify-idem-01")
        self.assertFalse(first.idempotent_replay)
        self.assertTrue(second.idempotent_replay)
        self.assertEqual(first.ckpt_id, second.ckpt_id)

        old_recipe = self.ledger.get_active_recipe()
        self.ledger.publish_recipe(expected_version=1, updates={"base_lr": 0.05})
        with self.assertRaises(RecipeMismatchError):
            self.verify.run_synthesis_batch(
                readings,
                batch_key="verify-stale-v1",
                pinned_recipe=old_recipe,
            )

    def test_verification_summary_aggregates_counts_and_max_deviation(self) -> None:
        readings = self.fuzz.generate_synthetic_readings(
            SyntheticChamberConfig(sample_count=24, seed=706, overpressure_ratio=0.1)
        )
        self.verify.run_synthesis_batch(readings, batch_key="audit-ok-1")
        self.verify.run_synthesis_batch(readings, batch_key="audit-hold-1", simulated_deviation=2e-6)
        audit = self.verify.get_verification_summary()
        self.assertEqual(audit.committed_count, 1)
        self.assertEqual(audit.held_count, 1)
        self.assertAlmostEqual(audit.max_observed_deviation, 2e-6, places=12)
        self.assertTrue(audit.latest_checksum_valid)


if __name__ == "__main__":
    unittest.main()
