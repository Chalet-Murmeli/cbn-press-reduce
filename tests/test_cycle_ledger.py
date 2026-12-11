"""Unit tests for SQLite WAL cycle ledger versioning, idempotency, retraction, and rollback."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from cbn_press_reduce.cycle_ledger import (
    CycleLedgerService,
    OptimisticLockError,
    RecipeMismatchError,
    ShieldedAnvilRecord,
)


class TestCycleLedger(unittest.TestCase):
    """Verify WAL mode, optimistic locking, idempotency, retraction, and rollback isolation."""

    def setUp(self) -> None:
        self.ledger = CycleLedgerService(":memory:")

    def tearDown(self) -> None:
        self.ledger.close()

    def test_wal_journal_mode_enabled_on_file_backed_db(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_file = Path(tmp) / "press_ledger.db"
            svc = CycleLedgerService(db_file)
            try:
                snap = svc.get_snapshot()
                self.assertEqual(snap.journal_mode, "wal")
                self.assertEqual(snap.active_recipe.version, 1)
                self.assertEqual(snap.latest_checkpoint.step_index, 0)
            finally:
                svc.close()

    def test_optimistic_lock_rejects_stale_recipe_upgrade(self) -> None:
        v2 = self.ledger.publish_recipe(expected_version=1, updates={"base_lr": 0.05})
        self.assertEqual(v2.version, 2)
        with self.assertRaises(OptimisticLockError):
            self.ledger.publish_recipe(expected_version=1, updates={"base_lr": 0.04})
        self.assertEqual(self.ledger.get_active_recipe().version, 2)

    def test_idempotent_batch_commit_prevents_double_write(self) -> None:
        first_commit, first_ckpt, replayed1 = self.ledger.commit_batch(
            batch_key="batch-idem-01",
            recipe_id="cbn-std-6x",
            recipe_version=1,
            step_index=1,
            weights=(0.45, 0.20, 0.22, -0.12, 0.08),
            bias=5.18,
            sample_count=24,
            active_count=24,
            blank_count=2,
            future_excluded=1,
            max_deviation=0.0,
        )
        second_commit, second_ckpt, replayed2 = self.ledger.commit_batch(
            batch_key="batch-idem-01",
            recipe_id="cbn-std-6x",
            recipe_version=1,
            step_index=2,
            weights=(0.99, 0.99, 0.99, 0.99, 0.99),
            bias=9.99,
            sample_count=48,
            active_count=24,
            blank_count=0,
            future_excluded=0,
            max_deviation=0.0,
        )
        self.assertFalse(replayed1)
        self.assertTrue(replayed2)
        self.assertEqual(first_commit.commit_id, second_commit.commit_id)
        self.assertEqual(first_ckpt.weights, second_ckpt.weights)

    def test_stale_recipe_version_commit_rejected(self) -> None:
        self.ledger.publish_recipe(expected_version=1, updates={"baseline_temp_k": 1680.0})
        with self.assertRaises(RecipeMismatchError):
            self.ledger.commit_batch(
                batch_key="batch-stale-v1",
                recipe_id="cbn-std-6x",
                recipe_version=1,
                step_index=1,
                weights=(0.41, 0.19, 0.24, -0.13, 0.08),
                bias=5.19,
                sample_count=12,
                active_count=12,
                blank_count=0,
                future_excluded=0,
                max_deviation=0.0,
            )

    def test_late_shard_retraction_restores_exact_prior_checkpoint(self) -> None:
        init_ckpt = self.ledger.get_latest_checkpoint()
        self.ledger.commit_batch(
            batch_key="batch-good-1",
            recipe_id="cbn-std-6x",
            recipe_version=1,
            step_index=1,
            weights=(0.44, 0.19, 0.24, -0.15, 0.10),
            bias=5.16,
            sample_count=20,
            active_count=20,
            blank_count=0,
            future_excluded=0,
            max_deviation=0.0,
            shielded_records=[
                ShieldedAnvilRecord(
                    batch_key="batch-good-1",
                    press_id="CBN-P01",
                    anvil_axis="Z+",
                    oil_pressure_mpa=118.0,
                    delta_from_median_mpa=40.0,
                    action="QUARANTINE",
                    scale_factor=0.0,
                    reason="overpressure",
                )
            ],
        )
        ckpt_good = self.ledger.get_latest_checkpoint()
        self.ledger.commit_batch(
            batch_key="batch-late-bad",
            recipe_id="cbn-std-6x",
            recipe_version=1,
            step_index=2,
            weights=(0.80, 0.80, 0.80, 0.80, 0.80),
            bias=6.50,
            sample_count=40,
            active_count=20,
            blank_count=0,
            future_excluded=0,
            max_deviation=0.0,
        )
        restored = self.ledger.retract_late_shard("batch-late-bad", reason="delayed_corrupt_shard")
        self.assertEqual(restored.ckpt_id, ckpt_good.ckpt_id)
        self.assertEqual(restored.weights, ckpt_good.weights)
        self.assertNotEqual(restored.ckpt_id, init_ckpt.ckpt_id)
        self.assertEqual(self.ledger.get_commit("batch-late-bad").status, "RETRACTED")

    def test_checkpoint_rollback_isolates_subsequent_recipes_and_weights(self) -> None:
        ckpt0 = self.ledger.get_latest_checkpoint()
        self.ledger.publish_recipe(expected_version=1, updates={"base_lr": 0.04})
        self.ledger.commit_batch(
            batch_key="batch-v2-1",
            recipe_id="cbn-std-6x",
            recipe_version=2,
            step_index=1,
            weights=(0.51, 0.21, 0.21, -0.11, 0.11),
            bias=5.12,
            sample_count=18,
            active_count=18,
            blank_count=0,
            future_excluded=0,
            max_deviation=0.0,
        )
        restored = self.ledger.rollback_to_checkpoint(ckpt0.ckpt_id, reason="revert_v2_drift")
        self.assertEqual(restored.weights, ckpt0.weights)
        self.assertEqual(restored.bias, ckpt0.bias)
        self.assertEqual(self.ledger.get_active_recipe().version, 1)
        self.assertEqual(self.ledger.get_commit("batch-v2-1").status, "ROLLED_BACK")


if __name__ == "__main__":
    unittest.main()
