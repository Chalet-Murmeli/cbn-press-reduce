"""Five-way parity fuzzer, fault replay harness, and bounded-memory tracemalloc bench."""

from __future__ import annotations

import math
import random
import time
import tracemalloc
from typing import Sequence

from cbn_press_reduce.anvil_fuzz.contracts import (
    DirtySwitchReplayReport,
    FiveWayParityReport,
    MemoryBenchReport,
    SyntheticChamberConfig,
)
from cbn_press_reduce.anvil_ingest.contracts import ANVIL_AXES, AnvilReading, IngestPolicy
from cbn_press_reduce.anvil_ingest.service import AnvilIngestService
from cbn_press_reduce.cell_calibrate.service import CellCalibrateService
from cbn_press_reduce.chamber_shield.service import ChamberShieldService
from cbn_press_reduce.cycle_ledger.contracts import (
    OptimisticLockError,
    RecipeMismatchError,
    SynthesisRecipe,
)
from cbn_press_reduce.cycle_ledger.service import CycleLedgerService
from cbn_press_reduce.hex_merge.service import HexMergeService
from cbn_press_reduce.press_accum.contracts import PressModelState
from cbn_press_reduce.press_accum.service import PressAccumService
from cbn_press_reduce.press_verify.service import PressVerifyService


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
            all_ok = all([opt_lock_rejected, stale_rejected, retraction_exact, rollback_exact, extreme_ok, fault_isolated])
            return DirtySwitchReplayReport(
                opt_lock_rejected, stale_rejected, retraction_exact, rollback_exact, extreme_ok, fault_isolated, all_ok,
                {"b1_status": res_b1.status, "v2_version": recipe_v2.version, "isolated_faults": len(cal_res.faults), "extreme_temp_variance": round(temp_stat.variance, 4)},
            )
        finally:
            ledger.close()

    def run_memory_bench(self, items: int = 600, batches: int = 30) -> MemoryBenchReport:
        """Benchmark streaming micro-batch throughput and peak memory via tracemalloc."""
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
            chunk = self.generate_synthetic_readings(
                SyntheticChamberConfig(sample_count=cur_n, seed=5000 + b_idx, blank_ratio=0.1, overpressure_ratio=0.05)
            )
            ing = self._ingest.ingest(chunk, IngestPolicy(micro_batch_size=cur_n))
            cal = cal_svc.calibrate_batch(ing.accepted_readings, recipe=recipe)
            shd = self._shield.evaluate_batch(cal.samples, recipe=recipe, batch_key=f"bench-{b_idx}")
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
