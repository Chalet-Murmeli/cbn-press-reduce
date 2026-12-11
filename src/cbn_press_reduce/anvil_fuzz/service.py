"""Five-way parity fuzzer, fault replay harness, and bounded-memory tracemalloc bench."""

from __future__ import annotations

import math
import random
import threading
import time
import tracemalloc
from dataclasses import replace
from typing import Sequence

from cbn_press_reduce.anvil_fuzz.contracts import (
    DirtySwitchReplayReport,
    FiveWayParityReport,
    MemoryBenchReport,
    ScenarioBenchResult,
    SplitBatchParityReport,
    StressBenchReport,
    SyntheticChamberConfig,
)
from cbn_press_reduce.anvil_ingest.contracts import ANVIL_AXES, AnvilReading, IngestPolicy
from cbn_press_reduce.anvil_ingest.service import AnvilIngestService
from cbn_press_reduce.cell_calibrate.service import CellCalibrateService
from cbn_press_reduce.chamber_shield.service import ChamberShieldService
from cbn_press_reduce.cycle_ledger.contracts import (
    EccentricReconciliation,
    OptimisticLockError,
    RecipeMismatchError,
    SynthesisRecipe,
)
from cbn_press_reduce.cycle_ledger.service import CycleLedgerService
from cbn_press_reduce.hex_merge.service import HexMergeService
from cbn_press_reduce.press_accum.contracts import PressModelState
from cbn_press_reduce.press_accum.service import PressAccumService
from cbn_press_reduce.press_verify.service import PressVerifyService

# Performance/memory envelope carried over from the existing tracemalloc stress baseline
# (the original unit test bounds a 72-item/6-batch run at 16 MiB peak).
STRESS_PEAK_LIMIT_KIB: float = 16_384.0
STRESS_ELAPSED_LIMIT_MS: float = 10_000.0


class AnvilFuzzService:
    """Provides deterministic synthetic data, 5-way parity checks, fault replay, and benching."""

    def __init__(self) -> None:
        self._ingest = AnvilIngestService()
        self._shield = ChamberShieldService()
        self._merger = HexMergeService()
        self._accum = PressAccumService(merger=self._merger)

    def generate_synthetic_readings(self, config: SyntheticChamberConfig | None = None) -> list[AnvilReading]:
        """Generate realistic deterministic six-anvil cubic press synthesis chamber readings."""
        cfg = config or SyntheticChamberConfig()
        rng = random.Random(cfg.seed)
        readings: list[AnvilReading] = []

        for idx in range(cfg.sample_count):
            press_id = f"CBN-P{(idx % max(cfg.press_count, 1)) + 1:02d}"
            axis = ANVIL_AXES[idx % len(ANVIL_AXES)]
            cycle_ts = cfg.base_ts + (idx // 6) * 60

            if rng.random() < cfg.blank_ratio:
                readings.append(
                    AnvilReading(press_id, axis, 9.9e6, -4.2e5, -999.0, 8.8e4, 7.7e4, 999.0, 1.0, True, cycle_ts, idx)
                )
                continue

            if rng.random() < cfg.future_ratio:
                cycle_ts = cfg.base_ts + 86_400 + idx

            oil = 118.0 + rng.uniform(2.0, 14.0) if rng.random() < cfg.overpressure_ratio else 78.0 + rng.uniform(-9.5, 9.5)
            power = 8.2 + rng.uniform(-2.1, 2.4)
            temp = 1650.0 + cfg.temp_offset_k + rng.uniform(-85.0, 95.0)
            seal = 2.8 + rng.uniform(-0.6, 0.7)
            hold = 18.0 + rng.uniform(-6.0, 8.0)
            if rng.random() < cfg.fault_ratio:
                temp = -999.0 if (idx % 2 == 0) else float("nan")

            clean_t = temp if math.isfinite(temp) else (1650.0 + cfg.temp_offset_k)
            true_gpa = (
                5.15 + 0.048 * (oil - 78.0) + 0.095 * (power - 8.2)
                + 0.0014 * (clean_t - (1650.0 + cfg.temp_offset_k))
                - 0.12 * (seal - 2.8) + 0.008 * (hold - 18.0) + rng.uniform(-0.03, 0.03)
            )
            readings.append(
                AnvilReading(
                    press_id, axis, round(oil, 4), round(power, 4),
                    temp if not math.isfinite(temp) else round(temp, 4),
                    round(seal, 4), round(hold, 4), round(max(true_gpa, 3.6), 5),
                    round(rng.uniform(0.55, 1.0), 4), False, cycle_ts, idx,
                )
            )
        return readings

    def generate_chamber_cycles(
        self,
        *,
        cycle_count: int = 12,
        seed: int = 3107,
        press_id: str = "CBN-P01",
        base_ts: int = 1_735_689_600,
        nominal_oil_mpa: float = 78.0,
        jitter_mpa: float = 0.6,
        eccentric_axis: str | None = "Z-",
        eccentric_oil_mpa: float = 98.0,
        blank_ratio: float = 0.0,
        fault_ratio: float = 0.0,
        temp_offset_k: float = 0.0,
        shuffled: bool = False,
    ) -> list[AnvilReading]:
        """Generate genuine full six-anvil cross-sections (one reading per axis per cycle).

        Unlike :meth:`generate_synthetic_readings` (which rotates axes across presses in a
        streaming ring), every ``(press_id, cycle_ts)`` here carries all six orthogonal axes,
        making exact cross-axis median eccentric-load arbitration well defined. An optional
        fixed eccentric axis produces a deterministic measured偏载 signal.
        """
        rng = random.Random(seed)
        readings: list[AnvilReading] = []
        seq = 0
        for cycle_idx in range(max(cycle_count, 1)):
            cycle_ts = base_ts + cycle_idx * 60
            for axis in ANVIL_AXES:
                oil = nominal_oil_mpa + rng.uniform(-jitter_mpa, jitter_mpa)
                if eccentric_axis is not None and axis == eccentric_axis:
                    oil = eccentric_oil_mpa + rng.uniform(-0.05, 0.05)
                power = 8.2 + rng.uniform(-0.2, 0.2)
                temp = 1650.0 + temp_offset_k + rng.uniform(-3.0, 3.0)
                seal = 2.8 + rng.uniform(-0.05, 0.05)
                hold = 18.0 + rng.uniform(-0.4, 0.4)

                if rng.random() < blank_ratio:
                    readings.append(
                        AnvilReading(
                            press_id, axis, 9.9e6, -4.2e5, -999.0, 8.8e4, 7.7e4, 999.0,
                            1.0, True, cycle_ts, seq,
                        )
                    )
                    seq += 1
                    continue

                if rng.random() < fault_ratio:
                    temp = -999.0 if (cycle_idx + ANVIL_AXES.index(axis)) % 2 == 0 else float("nan")

                clean_t = temp if math.isfinite(temp) else 1650.0 + temp_offset_k
                true_gpa = (
                    5.15 + 0.048 * (oil - 78.0) + 0.095 * (power - 8.2)
                    + 0.0014 * (clean_t - (1650.0 + temp_offset_k))
                    - 0.12 * (seal - 2.8) + 0.008 * (hold - 18.0) + rng.uniform(-0.01, 0.01)
                )
                readings.append(
                    AnvilReading(
                        press_id, axis, round(oil, 4), round(power, 4),
                        temp if not math.isfinite(temp) else round(temp, 4),
                        round(seal, 4), round(hold, 4), round(max(true_gpa, 3.6), 5),
                        round(rng.uniform(0.85, 1.0), 4), False, cycle_ts, seq,
                    )
                )
                seq += 1
        if shuffled:
            random.Random(seed + 919).shuffle(readings)
        return readings

    @staticmethod
    def partition_into_slices(
        readings: Sequence[AnvilReading], slice_count: int, seed: int = 4242, shuffle: bool = True
    ) -> list[list[AnvilReading]]:
        """Partition readings into deterministic, possibly order-permuted split slices."""
        items = list(readings)
        if shuffle:
            random.Random(seed).shuffle(items)
        count = max(1, min(int(slice_count), len(items)))
        bounds = [round(i * len(items) / count) for i in range(count + 1)]
        return [items[bounds[i]:bounds[i + 1]] for i in range(count) if bounds[i + 1] > bounds[i]]

    def _run_mode_step(
        self, readings: Sequence[AnvilReading], recipe: SynthesisRecipe,
        initial_state: PressModelState, micro_batch_size: int | None,
    ) -> tuple[PressModelState, float, int]:
        cal_svc = CellCalibrateService()
        ing = self._ingest.ingest(readings, IngestPolicy(micro_batch_size=micro_batch_size or max(len(readings), 1)))
        cal = cal_svc.calibrate_batch(ing.accepted_readings, recipe=recipe)
        shd = self._shield.evaluate_batch(cal.samples, recipe=recipe, batch_key="parity")
        merged = self._merger.reduce_samples(
            shd.shielded_samples, initial_state.weights, initial_state.bias, micro_batch_size=micro_batch_size
        )
        step = self._accum.apply_merged_gradient(initial_state, merged, recipe)
        return step.next_state, merged.mean_loss, merged.active_count

    def run_five_way_parity(
        self, sample_count: int = 96, seed: int = 1103, micro_batch_size: int = 7, tolerance: float = 1e-12
    ) -> FiveWayParityReport:
        """Verify exact equivalence across single, micro, full, shuffled, and blank-masked modes."""
        base = self.generate_synthetic_readings(
            SyntheticChamberConfig(sample_count=sample_count, seed=seed, overpressure_ratio=0.08)
        )
        recipe = SynthesisRecipe(recipe_id="cbn-std-6x", version=1, active=True)
        init_state = PressModelState((0.42, 0.18, 0.25, -0.14, 0.09), 5.20, 0, recipe.recipe_id, recipe.version, 0)

        shuffled = list(base)
        random.Random(seed + 77).shuffle(shuffled)
        blank_padded: list[AnvilReading] = []
        for idx, item in enumerate(base):
            blank_padded.append(item)
            if idx % 3 == 0:
                blank_padded.append(
                    AnvilReading(item.press_id, item.anvil_axis, 1.23e7, -9.87e6, float("nan"), 5.55e5, 9.99e5, -888.0, 1.0, True, item.cycle_ts, 100_000 + idx)
                )

        modes = {
            "single": self._run_mode_step(base, recipe, init_state, 1),
            "micro": self._run_mode_step(base, recipe, init_state, micro_batch_size),
            "full": self._run_mode_step(base, recipe, init_state, None),
            "shuffled": self._run_mode_step(shuffled, recipe, init_state, micro_batch_size),
            "blank_masked": self._run_mode_step(blank_padded, recipe, init_state, micro_batch_size),
        }
        ref_state, ref_loss, ref_active = modes["full"]
        max_w = max_b = max_l = 0.0
        mode_losses: dict[str, float] = {}
        for name, (state, loss, active) in modes.items():
            mode_losses[name] = loss
            if active != ref_active:
                max_w = float("inf")
            max_w = max(max_w, max(abs(a - b) for a, b in zip(state.weights, ref_state.weights)))
            max_b = max(max_b, abs(state.bias - ref_state.bias))
            max_l = max(max_l, abs(loss - ref_loss))

        overall = max(max_w, max_b, max_l)
        return FiveWayParityReport(
            sample_count, ref_active, micro_batch_size, max_w, max_b, max_l, overall,
            overall <= tolerance, mode_losses, ref_state.weights, ref_state.bias,
        )

    def run_fault_replay(self) -> DirtySwitchReplayReport:
        """Replay recipe version race, stale commit, retraction, rollback, and sensor faults."""
        ledger = CycleLedgerService(":memory:")
        try:
            verify = PressVerifyService(ledger=ledger)
            recipe_v1 = ledger.get_active_recipe()
            ckpt_init = ledger.get_latest_checkpoint()
            b1_data = self.generate_synthetic_readings(SyntheticChamberConfig(sample_count=36, seed=2101))
            res_b1 = verify.run_synthesis_batch(b1_data, batch_key="replay-b1", micro_batch_size=6)
            ckpt_b1 = ledger.get_latest_checkpoint()

            recipe_v2 = ledger.publish_recipe(1, {"baseline_oil_mpa": 80.5, "base_lr": 0.06, "notes": "v2_high_press"})
            opt_lock_rejected = False
            try:
                ledger.publish_recipe(1, {"base_lr": 0.05})
            except OptimisticLockError:
                opt_lock_rejected = True

            stale_rejected = False
            try:
                verify.run_synthesis_batch(b1_data, batch_key="replay-stale-v1", micro_batch_size=6, pinned_recipe=recipe_v1)
            except RecipeMismatchError:
                stale_rejected = True

            b2_data = self.generate_synthetic_readings(SyntheticChamberConfig(sample_count=30, seed=2102))
            verify.run_synthesis_batch(b2_data, batch_key="replay-b2", micro_batch_size=5)
            restored_retract = ledger.retract_late_shard("replay-b2", reason="late_anomalous_press_shard")
            retraction_exact = (
                restored_retract.weights == ckpt_b1.weights
                and restored_retract.bias == ckpt_b1.bias
                and restored_retract.recipe_version == recipe_v2.version
            )

            restored_init = ledger.rollback_to_checkpoint(ckpt_init.ckpt_id, reason="full_rollback_verification")
            rollback_exact = (
                restored_init.weights == ckpt_init.weights
                and restored_init.bias == ckpt_init.bias
                and restored_init.recipe_version == ckpt_init.recipe_version
            )

            cal_svc = CellCalibrateService(ledger=ledger)
            extreme = self.generate_synthetic_readings(
                SyntheticChamberConfig(sample_count=24, seed=2103, temp_offset_k=1.0e9, fault_ratio=0.25)
            )
            temp_stat = next(s for s in cal_svc.compute_shift_invariant_stats(extreme) if s.channel_name == "cavity_temp_k")
            extreme_ok = math.isfinite(temp_stat.variance) and temp_stat.variance > 0.0
            cal_res = cal_svc.calibrate_batch(extreme, recipe=recipe_v1)
            fault_isolated = len(cal_res.faults) > 0 and all(all(math.isfinite(x) for x in s.features) for s in cal_res.samples)
            legacy_ok = all([opt_lock_rejected, stale_rejected, retraction_exact, rollback_exact, extreme_ok, fault_isolated])

            missing_axis_ok, missing_axis_detail = self._replay_missing_axis_hold()
            eccentric_ok, eccentric_detail = self._replay_eccentric_measurement()
            reconcile_ok, reconcile_detail = self._replay_reconciliation_isolation()
            concurrent_ok, concurrent_detail = self._replay_concurrent_reconciliation()
            split_report = self.run_split_batch_parity()
            split_ok = split_report.equivalent
            stress_report = self.run_stress_scenarios(items=300, batches=15)
            stress_ok = stress_report.all_within_baseline

            all_ok = legacy_ok and all([
                missing_axis_ok, eccentric_ok, reconcile_ok, concurrent_ok, split_ok, stress_ok,
            ])
            return DirtySwitchReplayReport(
                opt_lock_rejected, stale_rejected, retraction_exact, rollback_exact, extreme_ok, fault_isolated, all_ok,
                {
                    "b1_status": res_b1.status,
                    "v2_version": recipe_v2.version,
                    "isolated_faults": len(cal_res.faults),
                    "extreme_temp_variance": round(temp_stat.variance, 4),
                    "missing_axis": missing_axis_detail,
                    "eccentric_measurement": eccentric_detail,
                    "reconciliation_isolation": reconcile_detail,
                    "concurrent_reconciliation": concurrent_detail,
                    "split_batch_parity": split_report.to_dict(),
                    "stress_baseline": stress_report.to_dict(),
                },
                missing_axis_weight_held=missing_axis_ok,
                eccentric_delta_matches_measurement=eccentric_ok,
                rollback_reconciliation_exact=reconcile_ok,
                concurrent_reconciliation_consistent=concurrent_ok,
                split_batch_parity_exact=split_ok,
                stress_baseline_within_limits=stress_ok,
            )
        finally:
            ledger.close()

    @staticmethod
    def _eccentric_fixture_readings(*, drop_axes: tuple[str, ...] = (), batch_ts: int = 1_735_689_600) -> list[AnvilReading]:
        """Hand-built six-axis cross-section with a measured Z- eccentric load (78.35 median)."""
        oils = {
            "X+": 78.0, "X-": 78.5, "Y+": 79.0, "Y-": 77.5,
            "Z+": 78.2, "Z-": 98.0,
        }
        readings: list[AnvilReading] = []
        for idx, axis in enumerate(ANVIL_AXES):
            if axis in drop_axes:
                continue
            readings.append(
                AnvilReading(
                    press_id="CBN-P01", anvil_axis=axis, oil_pressure_mpa=oils[axis],
                    heating_power_kw=8.2, cavity_temp_k=1650.0, pyrophyllite_seal_mm=2.8,
                    hold_minutes=18.0, target_cell_gpa=5.2, sample_conf=1.0,
                    is_blank_slot=False, cycle_ts=batch_ts, seq_id=idx,
                )
            )
        return readings

    def _replay_missing_axis_hold(self) -> tuple[bool, dict]:
        """Missing several anvils: weights stay frozen but measured eccentric evidence remains."""
        ledger = CycleLedgerService(":memory:")
        try:
            verify = PressVerifyService(ledger=ledger)
            before = ledger.get_latest_checkpoint()
            readings = self._eccentric_fixture_readings(drop_axes=("X+", "X-"))
            result = verify.run_synthesis_batch(readings, batch_key="replay-missing-axes", micro_batch_size=3)
            after = ledger.get_latest_checkpoint()
            held = result.status == "HELD"
            reason_ok = "missing_anvil_axes" in result.parity.hold_reason
            weights_frozen = before.ckpt_id == after.ckpt_id and before.weights == after.weights
            evidence = ledger.list_eccentric_evidence(batch_key="replay-missing-axes", adopted_only=False)
            z_minus = next((r for r in evidence if r.anvil_axis == "Z-"), None)
            measured_supported = z_minus is not None and z_minus.measured_support and not z_minus.adopted
            recon = ledger.reconcile_eccentric_loads()
            ok = held and reason_ok and weights_frozen and measured_supported and recon.adopted_count == 0
            return ok, {
                "status": result.status,
                "hold_reason": result.parity.hold_reason,
                "covered_axes": list(result.covered_axes),
                "missing_axes": list(result.missing_axes),
                "weights_frozen": weights_frozen,
                "evidence_rows": len(evidence),
                "z_minus_delta": z_minus.delta_from_median_mpa if z_minus else None,
                "z_minus_adopted": z_minus.adopted if z_minus else None,
                "adopted_count": recon.adopted_count,
            }
        finally:
            ledger.close()

    def _replay_eccentric_measurement(self) -> tuple[bool, dict]:
        """Persisted delta_from_median_mpa must equal the exact measured cross-axis deviation."""
        ledger = CycleLedgerService(":memory:")
        try:
            verify = PressVerifyService(ledger=ledger)
            readings = self._eccentric_fixture_readings()
            result = verify.run_synthesis_batch(readings, batch_key="replay-eccentric-measure", micro_batch_size=3)
            rows = ledger.list_eccentric_evidence(batch_key="replay-eccentric-measure")
            z_minus = next((r for r in rows if r.anvil_axis == "Z-"), None)
            expected_median = 78.35
            expected_delta = abs(98.0 - expected_median)
            ok = (
                result.status == "COMMITTED"
                and z_minus is not None
                and abs(z_minus.median_oil_mpa - expected_median) < 1e-9
                and abs(z_minus.delta_from_median_mpa - expected_delta) < 1e-9
                and z_minus.action == "DOWNWEIGHT"
                and z_minus.adopted
            )
            return ok, {
                "status": result.status,
                "z_minus_median": z_minus.median_oil_mpa if z_minus else None,
                "z_minus_delta": z_minus.delta_from_median_mpa if z_minus else None,
                "expected_delta": expected_delta,
                "action": z_minus.action if z_minus else None,
                "record_count": result.eccentric_record_count,
            }
        finally:
            ledger.close()

    def _replay_reconciliation_isolation(self) -> tuple[bool, dict]:
        """Rollback/retraction reconciliation must exclude voided batches' eccentric evidence."""
        ledger = CycleLedgerService(":memory:")
        try:
            verify = PressVerifyService(ledger=ledger)
            batch_a = self._eccentric_fixture_readings(batch_ts=1_735_689_600)
            batch_b = self._eccentric_fixture_readings(batch_ts=1_735_689_660)
            res_a = verify.run_synthesis_batch(batch_a, batch_key="recon-batch-a", micro_batch_size=3)
            res_b = verify.run_synthesis_batch(batch_b, batch_key="recon-batch-b", micro_batch_size=3)
            ckpt_a = ledger.get_commit("recon-batch-a").ckpt_id

            ledger.retract_late_shard("recon-batch-b", reason="voided_batch_b")
            recon_after_retract = ledger.reconcile_eccentric_loads()
            retract_ok = (
                set(recon_after_retract.adopted_batch_keys) == {"recon-batch-a"}
                and "recon-batch-b" in recon_after_retract.voided_batch_keys
                and all(r.batch_key != "recon-batch-b" for r in recon_after_retract.adopted_records)
                and recon_after_retract.consistent
            )

            ledger.rollback_to_checkpoint(int(ckpt_a), reason="recon_full_rollback")
            recon_after_rollback = ledger.reconcile_eccentric_loads()
            # Rolling back to A's own checkpoint keeps A's evidence adopted (current weights = A).
            rollback_ok = (
                set(recon_after_rollback.adopted_batch_keys) == {"recon-batch-a"}
                and recon_after_rollback.current_ckpt_id == ckpt_a
                and recon_after_rollback.consistent
            )

            # A second ledger exercises checkpoint rollback voiding both later batches.
            ledger2 = CycleLedgerService(":memory:")
            try:
                verify2 = PressVerifyService(ledger=ledger2)
                verify2.run_synthesis_batch(self._eccentric_fixture_readings(batch_ts=1000), batch_key="rb-a")
                ckpt0 = ledger2.get_latest_checkpoint()  # after rb-a
                verify2.run_synthesis_batch(self._eccentric_fixture_readings(batch_ts=2000), batch_key="rb-b")
                verify2.run_synthesis_batch(self._eccentric_fixture_readings(batch_ts=3000), batch_key="rb-c")
                ledger2.rollback_to_checkpoint(ckpt0.ckpt_id, reason="rollback_to_a")
                recon = ledger2.reconcile_eccentric_loads()
                cascade_ok = set(recon.adopted_batch_keys) == {"rb-a"} and set(recon.voided_batch_keys) == {"rb-b", "rb-c"}
            finally:
                ledger2.close()

            ok = res_a.status == "COMMITTED" and res_b.status == "COMMITTED" and retract_ok and rollback_ok and cascade_ok
            return ok, {
                "retract_adopted": list(recon_after_retract.adopted_batch_keys),
                "retract_voided": list(recon_after_retract.voided_batch_keys),
                "rollback_adopted": list(recon_after_rollback.adopted_batch_keys),
                "cascade_adopted": list(recon.adopted_batch_keys),
                "cascade_voided": list(recon.voided_batch_keys),
            }
        finally:
            ledger.close()

    def _replay_concurrent_reconciliation(self) -> tuple[bool, dict]:
        """Concurrent rollback + reconciliation: every snapshot only adopts live evidence."""
        ledger = CycleLedgerService(":memory:")
        errors: list[str] = []
        snapshots: list[EccentricReconciliation] = []
        try:
            verify = PressVerifyService(ledger=ledger)
            batch_keys = [f"conc-batch-{i}" for i in range(4)]
            ckpt_ids: dict[str, int] = {}
            for i, key in enumerate(batch_keys):
                readings = self._eccentric_fixture_readings(batch_ts=1_735_690_000 + i * 60)
                res = verify.run_synthesis_batch(readings, batch_key=key, micro_batch_size=3)
                if res.status != "COMMITTED":
                    errors.append(f"setup {key} status {res.status}")
                commit = ledger.get_commit(key)
                ckpt_ids[key] = int(commit.ckpt_id)

            barrier = threading.Barrier(6)

            def reconcile_worker() -> None:
                barrier.wait()
                try:
                    for _ in range(25):
                        snap = ledger.reconcile_eccentric_loads()
                        snapshots.append(snap)
                        for row in snap.adopted_records:
                            if not (
                                row.commit_status == "COMMITTED"
                                and row.commit_ckpt_id is not None
                                and not row.checkpoint_rolled_back
                            ):
                                errors.append(f"adopted stale row {row.batch_key}/{row.anvil_axis}")
                except Exception as exc:  # pragma: no cover - recorded for replay verdict
                    errors.append(f"reconcile worker: {type(exc).__name__}: {exc}")

            def rollback_worker(target: str, mode: str) -> None:
                barrier.wait()
                try:
                    for _ in range(3):
                        if mode == "retract":
                            ledger.retract_late_shard(target, reason="concurrent_retract")
                        else:
                            ledger.rollback_to_checkpoint(ckpt_ids[target], reason="concurrent_rollback")
                except (KeyError, ValueError, RuntimeError) as exc:
                    # Competing rollbacks may target an already-isolated lineage; the ledger
                    # guarantees atomicity, so such rejections are acceptable.
                    pass
                except Exception as exc:  # pragma: no cover
                    errors.append(f"rollback worker {target}: {type(exc).__name__}: {exc}")

            threads = [threading.Thread(target=reconcile_worker)]
            threads += [
                threading.Thread(target=rollback_worker, args=(batch_keys[3], "retract")),
                threading.Thread(target=rollback_worker, args=(batch_keys[1], "rollback")),
                threading.Thread(target=reconcile_worker),
                threading.Thread(target=reconcile_worker),
                threading.Thread(target=reconcile_worker),
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=30)
            if any(t.is_alive() for t in threads):
                errors.append("concurrent workers did not finish")

            final = ledger.reconcile_eccentric_loads()
            final_consistent = final.consistent and all(
                r.adopted for r in final.adopted_records
            )
            ok = not errors and final_consistent and len(snapshots) > 0
            return ok, {
                "snapshots": len(snapshots),
                "errors": errors[:5],
                "final_adopted": list(final.adopted_batch_keys),
                "final_voided": list(final.voided_batch_keys),
                "final_consistent": final.consistent,
            }
        finally:
            ledger.close()

    def run_memory_bench(
        self,
        items: int = 600,
        batches: int = 30,
        config: SyntheticChamberConfig | None = None,
        measure_eccentric: bool = False,
    ) -> MemoryBenchReport:
        """Benchmark streaming micro-batch throughput and peak memory via tracemalloc.

        With ``config=None`` the original deterministic baseline stream is reproduced exactly.
        A ``SyntheticChamberConfig`` (e.g. ``temp_offset_k=1e9`` / ``fault_ratio``) drives the
        same streaming loop under large-offset or broken-thermocouple conditions; when
        ``measure_eccentric`` is set the measured cross-axis eccentric analysis runs per chunk
        without retaining chunk payloads across iterations.
        """
        if items <= 0 or batches <= 0:
            raise ValueError("items and batches must be positive integers")
        batch_size = max(1, (items + batches - 1) // batches)
        recipe = SynthesisRecipe(recipe_id="cbn-std-6x", version=1, active=True)
        cal_svc = CellCalibrateService()
        state = PressModelState((0.42, 0.18, 0.25, -0.14, 0.09), 5.20, 0, recipe.recipe_id, recipe.version, 0)

        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        else:
            tracemalloc.reset_peak()

        start_t = time.perf_counter()
        processed = 0
        last_loss = 0.0
        for b_idx in range(batches):
            cur_n = min(batch_size, items - processed)
            if cur_n <= 0:
                break
            if config is None:
                chunk_config = SyntheticChamberConfig(
                    sample_count=cur_n, seed=5000 + b_idx, blank_ratio=0.1, overpressure_ratio=0.05
                )
            else:
                chunk_config = replace(config, sample_count=cur_n, seed=int(config.seed) + b_idx)
            chunk = self.generate_synthetic_readings(chunk_config)
            ing = self._ingest.ingest(chunk, IngestPolicy(micro_batch_size=cur_n))
            cal = cal_svc.calibrate_batch(ing.accepted_readings, recipe=recipe)
            shd = self._shield.evaluate_batch(cal.samples, recipe=recipe, batch_key=f"bench-{b_idx}")
            if measure_eccentric:
                self._ingest.assess_axis_coverage(ing.accepted_readings)
                self._shield.measure_eccentric_loads(
                    ing.accepted_readings, recipe=recipe, batch_key=f"bench-ecc-{b_idx}"
                )
            merged = self._merger.reduce_samples(shd.shielded_samples, state.weights, state.bias, max(1, cur_n // 2))
            state = self._accum.apply_merged_gradient(state, merged, recipe).next_state
            last_loss = merged.mean_loss
            processed += cur_n

        elapsed_s = max(time.perf_counter() - start_t, 1e-9)
        cur_bytes, peak_bytes = tracemalloc.get_traced_memory()
        if not was_tracing:
            tracemalloc.stop()
        return MemoryBenchReport(
            processed, batches, batch_size, elapsed_s * 1000.0, processed / elapsed_s,
            cur_bytes / 1024.0, peak_bytes / 1024.0, peak_bytes / float(max(processed, 1)),
            state.step_index, last_loss,
        )

    SCENARIO_CONFIGS: dict[str, SyntheticChamberConfig] = {
        "large_offset": SyntheticChamberConfig(
            seed=1103, temp_offset_k=1.0e9, blank_ratio=0.1, overpressure_ratio=0.05
        ),
        "broken_tc": SyntheticChamberConfig(
            seed=1103, fault_ratio=0.5, blank_ratio=0.1, overpressure_ratio=0.05
        ),
        "combined": SyntheticChamberConfig(
            seed=1103, temp_offset_k=1.0e9, fault_ratio=0.25,
            blank_ratio=0.1, overpressure_ratio=0.06,
        ),
    }

    def run_condition_bench(
        self, scenario: str = "combined", items: int = 600, batches: int = 30
    ) -> MemoryBenchReport:
        """Run the streaming bench under a named large-offset/broken-TC condition."""
        key = scenario.replace("-", "_").replace(" ", "_").lower()
        aliases = {
            "largeoffset": "large_offset", "offset": "large_offset", "large-offset": "large_offset",
            "brokentc": "broken_tc", "broken-thermocouple": "broken_tc", "thermocouple": "broken_tc",
            "large_offset_broken_tc": "combined", "all_extreme": "combined",
        }
        key = aliases.get(key, key)
        config = self.SCENARIO_CONFIGS.get(key)
        if config is None:
            raise ValueError(f"Unknown bench scenario: {scenario!r}")
        return self.run_memory_bench(items=items, batches=batches, config=config, measure_eccentric=True)

    def run_stress_scenarios(self, items: int = 600, batches: int = 30) -> StressBenchReport:
        """Compare baseline and extreme-condition benches against the existing resource envelope."""
        baseline = self.run_memory_bench(items=items, batches=batches)
        results: list[ScenarioBenchResult] = []
        for scenario in ("large_offset", "broken_tc", "combined"):
            bench = self.run_condition_bench(scenario, items=items, batches=batches)
            peak_ok = bench.peak_mem_kib <= STRESS_PEAK_LIMIT_KIB
            elapsed_ok = bench.elapsed_ms <= STRESS_ELAPSED_LIMIT_MS and bench.samples_per_sec > 0.0
            results.append(
                ScenarioBenchResult(
                    scenario=scenario,
                    bench=bench,
                    baseline_elapsed_ms=baseline.elapsed_ms,
                    baseline_peak_mem_kib=baseline.peak_mem_kib,
                    peak_within_baseline=peak_ok,
                    elapsed_within_baseline=elapsed_ok,
                    within_baseline=peak_ok and elapsed_ok,
                )
            )
        return StressBenchReport(
            items=items,
            batches=batches,
            baseline=baseline,
            scenarios=tuple(results),
            peak_limit_kib=STRESS_PEAK_LIMIT_KIB,
            elapsed_limit_ms=STRESS_ELAPSED_LIMIT_MS,
            all_within_baseline=all(item.within_baseline for item in results),
        )

    def run_split_batch_parity(
        self,
        cycles: int = 10,
        seed: int = 3107,
        micro_batch_size: int = 7,
        slice_count: int = 4,
        eccentric_axis: str | None = "Z-",
    ) -> SplitBatchParityReport:
        """Prove split/out-of-order slice submission matches the whole batch for weights and 偏载.

        Two independent ledgers start from the identical bootstrap checkpoint. The reference
        path submits the complete six-axis cycle stream in one call; the split path shuffles
        the stream, partitions it into ``slice_count`` slices (submitted out of order via
        :meth:`PressVerifyService.run_split_batch`). Calibration weights/bias and every
        measured eccentric delta must match exactly.
        """
        readings = self.generate_chamber_cycles(
            cycle_count=cycles, seed=seed, eccentric_axis=eccentric_axis
        )

        ledger_full = CycleLedgerService(":memory:")
        ledger_split = CycleLedgerService(":memory:")
        try:
            verify_full = PressVerifyService(ledger=ledger_full)
            verify_split = PressVerifyService(ledger=ledger_split)
            full = verify_full.run_synthesis_batch(
                readings, batch_key="split-parity-full", micro_batch_size=micro_batch_size
            )

            slices = self.partition_into_slices(readings, slice_count=slice_count, seed=seed + 13)
            # Submit slices in a deliberately permuted slice order.
            order = list(range(len(slices)))
            random.Random(seed + 29).shuffle(order)
            ordered_slices = [slices[i] for i in order]
            split = verify_split.run_split_batch(
                ordered_slices,
                batch_key="split-parity-sliced",
                micro_batch_size=max(3, micro_batch_size - 2),
            )

            full_rows = ledger_full.list_eccentric_evidence(batch_key="split-parity-full")
            split_rows = ledger_split.list_eccentric_evidence(batch_key="split-parity-sliced")

            def evidence_fingerprint(rows):
                return sorted(
                    (
                        r.press_id, r.cycle_ts, r.anvil_axis, round(r.oil_pressure_mpa, 9),
                        round(r.median_oil_mpa or 0.0, 9), round(r.delta_from_median_mpa, 9),
                        r.action, round(r.scale_factor, 9),
                    )
                    for r in rows
                )

            full_fp = evidence_fingerprint(full_rows)
            split_fp = evidence_fingerprint(split_rows)
            max_ecc_diff = 0.0
            for a, b in zip(full_fp, split_fp):
                if a[:3] != b[:3]:
                    max_ecc_diff = float("inf")
                    break
                max_ecc_diff = max(max_ecc_diff, abs(a[5] - b[5]), abs(a[4] - b[4]))
            if len(full_fp) != len(split_fp):
                max_ecc_diff = float("inf")

            max_w = max((abs(a - b) for a, b in zip(full.weights, split.weights)), default=0.0)
            max_b = abs(full.bias - split.bias)
            max_loss = abs(full.mean_loss - split.mean_loss)
            equivalent = (
                full.status == "COMMITTED"
                and split.status == "COMMITTED"
                and max_w == 0.0
                and max_b == 0.0
                and max_loss == 0.0
                and max_ecc_diff == 0.0
                and full.eccentric_record_count == split.eccentric_record_count
                and full.eccentric_evidence_count == split.eccentric_evidence_count
            )
            return SplitBatchParityReport(
                cycles=cycles,
                slice_count=len(ordered_slices),
                micro_batch_size=micro_batch_size,
                full_batch_key="split-parity-full",
                split_batch_key="split-parity-sliced",
                full_status=full.status,
                split_status=split.status,
                max_weight_diff=max_w,
                max_bias_diff=max_b,
                max_mean_loss_diff=max_loss,
                max_eccentric_delta_diff=max_ecc_diff,
                full_evidence_count=full.eccentric_evidence_count,
                split_evidence_count=split.eccentric_evidence_count,
                full_record_count=full.eccentric_record_count,
                split_record_count=split.eccentric_record_count,
                equivalent=equivalent,
                details={
                    "full_step_index": full.step_index,
                    "split_step_index": split.step_index,
                    "full_active_count": full.active_count,
                    "split_active_count": split.active_count,
                    "slice_sizes": [len(s) for s in ordered_slices],
                    "full_max_eccentric_delta": full.eccentric_max_delta_mpa,
                    "split_max_eccentric_delta": split.eccentric_max_delta_mpa,
                },
            )
        finally:
            ledger_full.close()
            ledger_split.close()

    # Descriptive entry-point aliases for split/eccentric equivalence and stress benches.
    run_eccentric_parity = run_split_batch_parity
    run_split_equivalence = run_split_batch_parity
    run_split_eccentric_parity = run_split_batch_parity
    run_scenario_bench = run_condition_bench
    run_stress_bench = run_stress_scenarios
