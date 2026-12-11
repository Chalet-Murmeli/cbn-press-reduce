"""End-to-end synthesis verification pipeline, parity checks, and anomalous batch holds."""

from __future__ import annotations

import math
from typing import Sequence

from cbn_press_reduce.anvil_ingest.contracts import AnvilReading, IngestPolicy
from cbn_press_reduce.anvil_ingest.service import AnvilIngestService
from cbn_press_reduce.cell_calibrate.service import CellCalibrateService
from cbn_press_reduce.chamber_shield.service import ChamberShieldService
from cbn_press_reduce.cycle_ledger.contracts import AnvilCheckpoint, SynthesisRecipe
from cbn_press_reduce.cycle_ledger.service import CycleLedgerService
from cbn_press_reduce.hex_merge.service import HexMergeService
from cbn_press_reduce.press_accum.contracts import PressModelState
from cbn_press_reduce.press_accum.service import PressAccumService
from cbn_press_reduce.press_verify.contracts import (
    BatchPipelineResult,
    ParityCheckReport,
    PressCommitAudit,
    VerifyPolicy,
)


class PressVerifyService:
    """Orchestrates calibrated micro-batch reduction with pre/post-commit parity guards."""

    def __init__(
        self,
        ledger: CycleLedgerService,
        policy: VerifyPolicy | None = None,
        ingest: AnvilIngestService | None = None,
        calibrate: CellCalibrateService | None = None,
        shield: ChamberShieldService | None = None,
        merger: HexMergeService | None = None,
        accum: PressAccumService | None = None,
    ) -> None:
        self._ledger = ledger
        self._policy = policy or VerifyPolicy()
        self._ingest = ingest or AnvilIngestService()
        self._calibrate = calibrate or CellCalibrateService(ledger=ledger)
        self._shield = shield or ChamberShieldService()
        self._merger = merger or HexMergeService()
        self._accum = accum or PressAccumService(merger=self._merger)

    def _evaluate_hold_conditions(
        self, max_diff: float, active_in: int, faults: int, quarantined: int, usable: int, loss: float
    ) -> str:
        if not math.isfinite(max_diff) or max_diff > self._policy.max_parity_deviation:
            return f"parity_deviation_exceeded({max_diff:.3e}>{self._policy.max_parity_deviation:.3e})"
        if not math.isfinite(loss) or loss > self._policy.max_acceptable_loss:
            return f"loss_threshold_exceeded({loss:.4f}>{self._policy.max_acceptable_loss:.4f})"
        if active_in > 0 and (faults / float(active_in)) > self._policy.max_fault_ratio:
            return f"thermocouple_fault_ratio_exceeded({faults / float(active_in):.2f}>{self._policy.max_fault_ratio:.2f})"
        non_fault = max(active_in - faults, 0)
        if non_fault > 0 and (quarantined / float(non_fault)) > self._policy.max_quarantine_ratio:
            return f"overpressure_quarantine_ratio_exceeded({quarantined / float(non_fault):.2f}>{self._policy.max_quarantine_ratio:.2f})"
        if usable < self._policy.min_active_samples:
            return f"insufficient_active_samples({usable}<{self._policy.min_active_samples})"
        return ""

    @staticmethod
    def verify_checkpoint_checksum(checkpoint: AnvilCheckpoint) -> bool:
        """Recompute checkpoint SHA-256 digest and compare against stored checksum."""
        expected = AnvilCheckpoint.compute_checksum(
            checkpoint.recipe_id, checkpoint.recipe_version, checkpoint.step_index, checkpoint.weights, checkpoint.bias
        )
        return expected == checkpoint.checksum

    def _build_result(
        self, commit, ckpt: AnvilCheckpoint, replayed: bool, active_count: int, blank_count: int,
        future_excluded: int, fault_count: int, downweighted: int, quarantined: int,
        mean_loss: float, micro_batch_size: int, shard_count: int, observed_diff: float, hold_reason: str,
    ) -> BatchPipelineResult:
        parity = ParityCheckReport(
            micro_batch_size=micro_batch_size,
            shard_count=shard_count,
            max_abs_diff=observed_diff,
            within_tolerance=observed_diff <= self._policy.max_parity_deviation,
            checksum_verified=self.verify_checkpoint_checksum(ckpt),
            hold_triggered=bool(hold_reason),
            hold_reason=hold_reason,
        )
        return BatchPipelineResult(
            batch_key=commit.batch_key,
            status=commit.status,
            idempotent_replay=replayed,
            recipe_id=commit.recipe_id,
            recipe_version=commit.recipe_version,
            ckpt_id=commit.ckpt_id,
            step_index=ckpt.step_index,
            weights=ckpt.weights,
            bias=ckpt.bias,
            active_count=active_count,
            blank_count=blank_count,
            future_excluded=future_excluded,
            fault_count=fault_count,
            downweighted_count=downweighted,
            quarantined_count=quarantined,
            mean_loss=mean_loss,
            parity=parity,
        )

    def run_synthesis_batch(
        self,
        readings: Sequence[AnvilReading],
        batch_key: str,
        cutoff_ts: int | None = None,
        micro_batch_size: int = 8,
        pinned_recipe: SynthesisRecipe | None = None,
        simulated_deviation: float = 0.0,
    ) -> BatchPipelineResult:
        """Execute full six-anvil batch reduction with pre-commit parity verification."""
        if not batch_key or not batch_key.strip():
            raise ValueError("batch_key must be non-empty")

        existing = self._ledger.get_commit(batch_key)
        if existing is not None:
            latest_ckpt = self._ledger.get_latest_checkpoint()
            return self._build_result(
                existing, latest_ckpt, True, existing.active_count, existing.blank_count,
                existing.future_excluded, 0, 0, 0, 0.0, micro_batch_size, 0,
                existing.max_deviation, existing.reason if existing.status == "HELD" else "",
            )

        recipe = pinned_recipe or self._ledger.get_active_recipe()
        model_state = PressModelState.from_checkpoint(self._ledger.get_latest_checkpoint())
        if model_state.recipe_version != recipe.version:
            model_state = self._accum.rebind_state_to_recipe(model_state, recipe)

        ing = self._ingest.ingest(
            readings, IngestPolicy(cutoff_ts=cutoff_ts, micro_batch_size=micro_batch_size)
        )
        cal = self._calibrate.calibrate_batch(ing.accepted_readings, recipe=recipe)
        shd = self._shield.evaluate_batch(cal.samples, recipe=recipe, batch_key=batch_key)

        micro_merged = self._merger.reduce_samples(
            shd.shielded_samples, model_state.weights, model_state.bias, micro_batch_size=micro_batch_size
        )
        full_merged = self._merger.reduce_samples(
            shd.shielded_samples, model_state.weights, model_state.bias, micro_batch_size=None
        )
        observed_diff = max(micro_merged.max_abs_diff(full_merged), float(simulated_deviation))
        shard_count = max(1, (len(shd.shielded_samples) + micro_batch_size - 1) // max(micro_batch_size, 1))
        hold_reason = self._evaluate_hold_conditions(
            observed_diff, ing.active_count, len(cal.faults), shd.quarantined_count,
            micro_merged.active_count, micro_merged.mean_loss,
        )

        if hold_reason:
            target_state, status, reason = model_state, "HELD", hold_reason
        else:
            target_state = self._accum.apply_merged_gradient(model_state, micro_merged, recipe).next_state
            status, reason = "COMMITTED", "parity_verified"

        commit, ckpt, replayed = self._ledger.commit_batch(
            batch_key=batch_key, recipe_id=recipe.recipe_id, recipe_version=recipe.version,
            step_index=target_state.step_index, weights=target_state.weights, bias=target_state.bias,
            sample_count=target_state.cumulative_samples, active_count=micro_merged.active_count,
            blank_count=ing.blank_masked_count, future_excluded=ing.future_excluded_count,
            max_deviation=observed_diff, shielded_records=shd.ledger_records, status=status, reason=reason,
        )
        return self._build_result(
            commit, ckpt, replayed, micro_merged.active_count, ing.blank_masked_count,
            ing.future_excluded_count, len(cal.faults), shd.downweighted_count,
            shd.quarantined_count, micro_merged.mean_loss, micro_batch_size, shard_count,
            observed_diff, hold_reason,
        )

    def get_verification_summary(self) -> PressCommitAudit:
        """Compute aggregate verification telemetry and checkpoint checksum status."""
        snap = self._ledger.get_snapshot()
        commits = self._ledger.list_commits(limit=1000)
        latest = snap.latest_checkpoint
        return PressCommitAudit(
            total_commits=len(commits),
            committed_count=snap.committed_batches,
            held_count=snap.held_batches,
            retracted_count=snap.retracted_batches,
            rolled_back_count=snap.rolled_back_batches,
            max_observed_deviation=max((c.max_deviation for c in commits), default=0.0),
            latest_ckpt_id=latest.ckpt_id,
            latest_checksum_valid=self.verify_checkpoint_checksum(latest),
            active_recipe_id=snap.active_recipe.recipe_id,
            active_recipe_version=snap.active_recipe.version,
            shielded_anvils_total=snap.shielded_anvils_total,
        )
