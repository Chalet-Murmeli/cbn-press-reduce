"""Acceptance tests for the six-anvil missing-axis, eccentric-evidence, and reconciliation fixes.

Covers the six production requirements:
1. Missing top hammers must suspend full-chamber calibration weight updates.
2. Persisted eccentric-load values must equal measured cross-axis median deviations.
3. Out-of-order split-slice submission must equal the whole-batch result and evidence.
4. Missing-axis maintenance queries still return measured-supported eccentric loads.
5. Post-rollback / concurrent reconciliation only adopts evidence still used by calibration.
6. Large-offset and broken-thermocouple benches stay inside the existing resource baseline.
"""

from __future__ import annotations

import sqlite3
import tempfile
import threading
import unittest
from pathlib import Path

from cbn_press_reduce.anvil_fuzz import (
    AnvilFuzzService,
    StressBenchReport,
    SyntheticChamberConfig,
)
from cbn_press_reduce.anvil_ingest import ANVIL_AXES, AnvilIngestService, AnvilReading
from cbn_press_reduce.chamber_shield import ChamberShieldService
from cbn_press_reduce.cycle_ledger import CycleLedgerService
from cbn_press_reduce.http_api import PressApiApplication
from cbn_press_reduce.press_verify import PressVerifyService, VerifyPolicy

BASE_TS = 1_735_689_600


def chamber_readings(
    *,
    oils: dict[str, float] | None = None,
    drop_axes: tuple[str, ...] = (),
    cycle_ts: int = BASE_TS,
    press_id: str = "CBN-P01",
    seed_seq: int = 0,
) -> list[AnvilReading]:
    """Build one deterministic six-axis cross-section with valid non-temperature channels."""
    default_oils = {
        "X+": 78.0,
        "X-": 78.5,
        "Y+": 79.0,
        "Y-": 77.5,
        "Z+": 78.2,
        "Z-": 98.0,
    }
    oils = {**default_oils, **(oils or {})}
    rows: list[AnvilReading] = []
    for idx, axis in enumerate(ANVIL_AXES):
        if axis in drop_axes:
            continue
        rows.append(
            AnvilReading(
                press_id=press_id,
                anvil_axis=axis,
                oil_pressure_mpa=oils[axis],
                heating_power_kw=8.2,
                cavity_temp_k=1650.0,
                pyrophyllite_seal_mm=2.8,
                hold_minutes=18.0,
                target_cell_gpa=5.2,
                sample_conf=1.0,
                is_blank_slot=False,
                cycle_ts=cycle_ts,
                seq_id=seed_seq + idx,
            )
        )
    return rows


class TestMissingAxisGate(unittest.TestCase):
    """Requirements 1 & 4: missing anvils hold weights but keep measured evidence queryable."""

    def setUp(self) -> None:
        self.ledger = CycleLedgerService(":memory:")
        self.verify = PressVerifyService(ledger=self.ledger)
        self.ingest = AnvilIngestService()
        self.fuzz = AnvilFuzzService()

    def tearDown(self) -> None:
        self.ledger.close()

    def test_batch_missing_several_axes_is_held_and_weights_frozen(self) -> None:
        before = self.ledger.get_latest_checkpoint()
        readings = chamber_readings(drop_axes=("X+", "X-"))
        result = self.verify.run_synthesis_batch(readings, batch_key="miss-axis-1", micro_batch_size=3)
        after = self.ledger.get_latest_checkpoint()

        self.assertEqual(result.status, "HELD")
        self.assertTrue(result.parity.hold_triggered)
        self.assertIn("missing_anvil_axes", result.parity.hold_reason)
        self.assertEqual(set(result.missing_axes), {"X+", "X-"})
        self.assertEqual(set(result.covered_axes), {"Y+", "Y-", "Z+", "Z-"})
        self.assertTrue(result.coverage_blocked)
        # No new checkpoint / weight transition.
        self.assertEqual(before.ckpt_id, after.ckpt_id)
        self.assertEqual(before.weights, after.weights)
        self.assertEqual(before.step_index, after.step_index)
        commit = self.ledger.get_commit("miss-axis-1")
        self.assertEqual(commit.status, "HELD")
        self.assertIsNone(commit.ckpt_id)

    def test_duplicate_missing_axis_batch_replays_held_without_rewrite(self) -> None:
        readings = chamber_readings(drop_axes=("X+", "X-"))
        first = self.verify.run_synthesis_batch(readings, batch_key="miss-idem")
        second = self.verify.run_synthesis_batch(readings, batch_key="miss-idem")
        self.assertEqual(first.status, "HELD")
        self.assertTrue(second.idempotent_replay)
        self.assertEqual(second.status, "HELD")
        self.assertIn("missing_anvil_axes", second.parity.hold_reason)
        self.assertIsNone(second.ckpt_id)
        self.assertEqual(self.ledger.get_commit("miss-idem").status, "HELD")

    def test_coverage_report_flags_insufficient_evidence(self) -> None:
        report = self.ingest.assess_axis_coverage(
            chamber_readings(drop_axes=("Z+", "Z-")), min_distinct_axes=6
        )
        self.assertFalse(report.sufficient_for_calibration)
        self.assertEqual(report.reported_axis_count, 4)
        self.assertTrue(any("missing_anvil_axes" in r for r in report.blocking_reasons))
        section = report.cross_sections[0]
        self.assertEqual(section.measured_count, 4)
        self.assertIn("Z+", section.missing_reported_axes)

    def test_strict_per_section_policy_holds_partial_cross_section(self) -> None:
        strict = PressVerifyService(
            ledger=self.ledger,
            policy=VerifyPolicy(min_distinct_axes=4, min_axes_per_cross_section=6),
        )
        result = strict.run_synthesis_batch(
            chamber_readings(drop_axes=("X+", "X-")), batch_key="strict-partial"
        )
        self.assertEqual(result.status, "HELD")
        self.assertIn("insufficient_cross_section_axes", result.parity.hold_reason)

    def test_maintenance_query_sees_measured_evidence_of_held_missing_axis_batch(self) -> None:
        readings = chamber_readings(drop_axes=("X+", "X-"))
        self.verify.run_synthesis_batch(readings, batch_key="miss-axis-maintenance", micro_batch_size=3)

        rows = self.verify.query_eccentric_loads(batch_key="miss-axis-maintenance")
        self.assertGreaterEqual(len(rows), 1)
        z_minus = next(r for r in rows if r.anvil_axis == "Z-")
        # Four-axis section oils [77.5, 78.2, 79, 98] -> median 78.6 -> delta 19.4.
        self.assertAlmostEqual(z_minus.median_oil_mpa, 78.6, places=9)
        self.assertAlmostEqual(z_minus.delta_from_median_mpa, 19.4, places=9)
        self.assertTrue(z_minus.measured_support)
        self.assertFalse(z_minus.adopted)
        self.assertEqual(z_minus.commit_status, "HELD")

        # Adopted-only reconciliation must not count the held batch.
        recon = self.verify.get_eccentric_reconciliation()
        self.assertEqual(recon.adopted_count, 0)
        self.assertIn("miss-axis-maintenance", recon.voided_batch_keys)

    def test_complete_six_axis_batch_commits_and_advances_weights(self) -> None:
        before = self.ledger.get_latest_checkpoint()
        result = self.verify.run_synthesis_batch(
            chamber_readings(), batch_key="complete-six", micro_batch_size=3
        )
        after = self.ledger.get_latest_checkpoint()
        self.assertEqual(result.status, "COMMITTED")
        self.assertTrue(result.parity.within_tolerance)
        self.assertEqual(after.step_index, before.step_index + 1)
        self.assertNotEqual(after.weights, before.weights)
        recon = self.verify.get_eccentric_reconciliation()
        self.assertEqual(recon.adopted_batch_keys, ("complete-six",))
        self.assertEqual(recon.adopted_count, result.eccentric_record_count)


class TestMeasuredEccentricValue(unittest.TestCase):
    """Requirement 2: eccentric delta is the measured median deviation, not baseline offset."""

    def setUp(self) -> None:
        self.shield = ChamberShieldService()
        self.recipe = self._recipe()

    @staticmethod
    def _recipe():
        from cbn_press_reduce.cycle_ledger import SynthesisRecipe

        return SynthesisRecipe(recipe_id="cbn-std-6x", version=1, active=True)

    def test_delta_from_median_matches_hand_computed_measurement(self) -> None:
        report = self.shield.measure_eccentric_loads(
            chamber_readings(), self.recipe, batch_key="ecc-measure"
        )
        z_minus = next(e for e in report.evidences if e.anvil_axis == "Z-")
        self.assertAlmostEqual(z_minus.median_oil_mpa, 78.35, places=9)
        self.assertAlmostEqual(z_minus.delta_from_median_mpa, 19.65, places=9)
        # Baseline-anchored delta would be |98 - 78| = 20.0 and must NOT be stored.
        self.assertNotAlmostEqual(z_minus.delta_from_median_mpa, 20.0, places=6)
        self.assertEqual(z_minus.action, "DOWNWEIGHT")
        self.assertAlmostEqual(z_minus.scale_factor, 14.0 / 19.65, places=12)
        record = report.ledger_records[0]
        self.assertEqual(record.anvil_axis, "Z-")
        self.assertAlmostEqual(record.delta_from_median_mpa, 19.65, places=9)
        self.assertEqual(record.cycle_ts, BASE_TS)
        self.assertEqual(record.active_axes, 6)
        self.assertEqual(record.missing_axes, ())

    def test_evidence_is_order_invariant(self) -> None:
        rows = chamber_readings()
        rep_a = self.shield.measure_eccentric_loads(rows, self.recipe, batch_key="perm")
        rep_b = self.shield.measure_eccentric_loads(list(reversed(rows)), self.recipe, batch_key="perm")
        fp_a = [(e.press_id, e.cycle_ts, e.anvil_axis, e.delta_from_median_mpa, e.action) for e in rep_a.evidences]
        fp_b = [(e.press_id, e.cycle_ts, e.anvil_axis, e.delta_from_median_mpa, e.action) for e in rep_b.evidences]
        self.assertEqual(sorted(fp_a), sorted(fp_b))
        self.assertEqual(rep_a.ledger_records, rep_b.ledger_records)

    def test_broken_thermocouple_axis_still_supports_eccentric_evidence(self) -> None:
        rows = chamber_readings()
        z_minus = next(r for r in rows if r.anvil_axis == "Z-")
        # Simulate a broken thermocouple on the eccentric axis while oil stays measured.
        object.__setattr__(z_minus, "cavity_temp_k", -999.0)
        report = self.shield.measure_eccentric_loads(rows, self.recipe, batch_key="tc-broken")
        z = next(e for e in report.evidences if e.anvil_axis == "Z-")
        self.assertTrue(z.measured_support)
        self.assertAlmostEqual(z.delta_from_median_mpa, 19.65, places=9)


class TestSplitOutOfOrderEquivalence(unittest.TestCase):
    """Requirement 3: split/out-of-order slices produce identical calibration and 偏载."""

    def setUp(self) -> None:
        self.fuzz = AnvilFuzzService()

    def test_fuzz_split_parity_report_is_exact(self) -> None:
        report = self.fuzz.run_split_batch_parity(cycles=8, seed=4242, micro_batch_size=7, slice_count=4)
        self.assertTrue(report.equivalent, msg=report.details)
        self.assertEqual(report.max_weight_diff, 0.0)
        self.assertEqual(report.max_bias_diff, 0.0)
        self.assertEqual(report.max_mean_loss_diff, 0.0)
        self.assertEqual(report.max_eccentric_delta_diff, 0.0)
        self.assertEqual(report.full_evidence_count, report.split_evidence_count)
        self.assertEqual(report.full_record_count, report.split_record_count)
        self.assertEqual(report.full_status, "COMMITTED")
        self.assertEqual(report.split_status, "COMMITTED")

    def test_direct_slice_assembly_matches_whole_batch_weights_and_records(self) -> None:
        readings = self.fuzz.generate_chamber_cycles(cycle_count=5, seed=99)
        slices = self.fuzz.partition_into_slices(readings, slice_count=3, seed=7)
        slices.reverse()

        ledger_full = CycleLedgerService(":memory:")
        ledger_split = CycleLedgerService(":memory:")
        try:
            full = PressVerifyService(ledger=ledger_full).run_synthesis_batch(
                readings, batch_key="direct-full", micro_batch_size=6
            )
            split = PressVerifyService(ledger=ledger_split).run_split_batch(
                slices, batch_key="direct-split", micro_batch_size=4
            )
            self.assertEqual(full.weights, split.weights)
            self.assertEqual(full.bias, split.bias)
            self.assertEqual(full.step_index, split.step_index)

            def fp(ledger, key):
                return sorted(
                    (r.anvil_axis, r.cycle_ts, round(r.delta_from_median_mpa, 12),
                     round(r.median_oil_mpa or 0.0, 12), r.action)
                    for r in ledger.list_eccentric_evidence(batch_key=key)
                )

            self.assertEqual(fp(ledger_full, "direct-full"), fp(ledger_split, "direct-split"))
        finally:
            ledger_full.close()
            ledger_split.close()


class TestRollbackReconciliation(unittest.TestCase):
    """Requirement 5: reconciliation only adopts evidence still accepted by current calibration."""

    def setUp(self) -> None:
        self.ledger = CycleLedgerService(":memory:")
        self.verify = PressVerifyService(ledger=self.ledger)

    def tearDown(self) -> None:
        self.ledger.close()

    def _commit_eccentric_batch(self, key: str, ts: int) -> int:
        result = self.verify.run_synthesis_batch(
            chamber_readings(cycle_ts=ts), batch_key=key, micro_batch_size=3
        )
        self.assertEqual(result.status, "COMMITTED", msg=result.parity.hold_reason)
        return int(self.ledger.get_commit(key).ckpt_id)

    def test_retract_then_rollback_excludes_voided_evidence(self) -> None:
        ckpt_a = self._commit_eccentric_batch("recon-a", BASE_TS)
        self._commit_eccentric_batch("recon-b", BASE_TS + 60)

        self.ledger.retract_late_shard("recon-b", reason="void-b")
        recon = self.ledger.reconcile_eccentric_loads()
        self.assertEqual(set(recon.adopted_batch_keys), {"recon-a"})
        self.assertIn("recon-b", recon.voided_batch_keys)
        self.assertTrue(recon.consistent)
        adopted = self.ledger.list_eccentric_evidence(adopted_only=True)
        self.assertEqual({r.batch_key for r in adopted}, {"recon-a"})

        self.ledger.rollback_to_checkpoint(ckpt_a, reason="back-to-a")
        recon2 = self.ledger.reconcile_eccentric_loads()
        self.assertEqual(set(recon2.adopted_batch_keys), {"recon-a"})
        self.assertEqual(recon2.current_ckpt_id, ckpt_a)

    def test_rollback_cascades_to_later_batches(self) -> None:
        self._commit_eccentric_batch("rb-a", 1000)
        ckpt_a = self.ledger.get_commit("rb-a").ckpt_id
        self._commit_eccentric_batch("rb-b", 2000)
        self._commit_eccentric_batch("rb-c", 3000)
        self.ledger.rollback_to_checkpoint(int(ckpt_a), reason="cascade")
        recon = self.ledger.reconcile_eccentric_loads()
        self.assertEqual(set(recon.adopted_batch_keys), {"rb-a"})
        self.assertEqual(set(recon.voided_batch_keys), {"rb-b", "rb-c"})

    def test_concurrent_rollback_and_reconcile_never_adopts_stale_evidence(self) -> None:
        keys = [f"conc-{i}" for i in range(4)]
        ckpts: dict[str, int] = {}
        for i, key in enumerate(keys):
            self._commit_eccentric_batch(key, BASE_TS + 1000 + i * 60)
            ckpts[key] = int(self.ledger.get_commit(key).ckpt_id)

        errors: list[str] = []
        snapshots: list[int] = []
        barrier = threading.Barrier(5)

        def reader() -> None:
            barrier.wait()
            for _ in range(15):
                snap = self.ledger.reconcile_eccentric_loads()
                snapshots.append(snap.adopted_count)
                for row in snap.adopted_records:
                    if row.commit_status != "COMMITTED" or row.checkpoint_rolled_back or not row.adopted:
                        errors.append(f"stale adoption {row.batch_key}")

        def rollback(key: str, mode: str) -> None:
            barrier.wait()
            try:
                if mode == "retract":
                    self.ledger.retract_late_shard(key, reason="race")
                else:
                    self.ledger.rollback_to_checkpoint(ckpts[key], reason="race")
            except (KeyError, ValueError, RuntimeError):
                pass

        threads = [threading.Thread(target=reader) for _ in range(3)]
        threads += [
            threading.Thread(target=rollback, args=(keys[3], "retract")),
            threading.Thread(target=rollback, args=(keys[1], "rollback")),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)
        self.assertFalse([t for t in threads if t.is_alive()])
        self.assertEqual(errors, [])
        self.assertGreater(len(snapshots), 0)
        final = self.ledger.reconcile_eccentric_loads()
        self.assertTrue(final.consistent)
        self.assertTrue(all(r.adopted for r in final.adopted_records))


class TestStressBenchBaseline(unittest.TestCase):
    """Requirement 6: large-offset and broken-TC runs keep time/peak-memory baseline envelope."""

    def setUp(self) -> None:
        self.fuzz = AnvilFuzzService()

    def test_large_offset_and_broken_tc_bench_within_baseline(self) -> None:
        for scenario_config in (
            SyntheticChamberConfig(seed=1, temp_offset_k=1.0e9, fault_ratio=0.0),
            SyntheticChamberConfig(seed=2, temp_offset_k=0.0, fault_ratio=0.5),
            SyntheticChamberConfig(seed=3, temp_offset_k=1.0e9, fault_ratio=0.25),
        ):
            report = self.fuzz.run_memory_bench(
                items=120, batches=6, config=scenario_config, measure_eccentric=True
            )
            self.assertEqual(report.items, 120)
            self.assertEqual(report.final_step_index, 6)
            self.assertGreater(report.samples_per_sec, 0.0)
            self.assertLess(report.peak_mem_kib, 16_384.0)
            self.assertLess(report.elapsed_ms, 10_000.0)

    def test_stress_scenarios_report_all_within_baseline(self) -> None:
        report: StressBenchReport = self.fuzz.run_stress_scenarios(items=120, batches=6)
        self.assertTrue(report.all_within_baseline)
        self.assertEqual({s.scenario for s in report.scenarios}, {"large_offset", "broken_tc", "combined"})
        for scenario in report.scenarios:
            self.assertTrue(scenario.within_baseline, msg=scenario.scenario)

    def test_legacy_bench_signature_unchanged(self) -> None:
        report = self.fuzz.run_memory_bench(items=48, batches=4)
        self.assertEqual(report.final_step_index, 4)
        self.assertLess(report.peak_mem_kib, 16_384.0)


class TestHttpEccentricContract(unittest.TestCase):
    """HTTP surface for the new evidence/reconciliation contracts and slice payloads."""

    def setUp(self) -> None:
        self.app = PressApiApplication(":memory:")
        self.fuzz = AnvilFuzzService()

    def tearDown(self) -> None:
        self.app.close()

    def test_eccentric_routes_and_slice_submission(self) -> None:
        code, routes = self.app.dispatch("GET", "/routes")
        paths = {r["path"] for r in routes["routes"]}
        self.assertIn("/api/press/eccentric-loads", paths)
        self.assertIn("/api/press/reconciliation", paths)

        cycles = self.fuzz.generate_chamber_cycles(cycle_count=3, seed=31)
        slices = self.fuzz.partition_into_slices(cycles, slice_count=2, seed=4)
        code, body = self.app.dispatch(
            "POST",
            "/api/press/cycles",
            {"batch_key": "http-slice", "micro_batch_size": 4,
             "slices": [[r.to_dict() for r in sl] for sl in slices]},
        )
        self.assertEqual(code, 200, msg=body)
        self.assertEqual(body["status"], "COMMITTED")

        code, recon = self.app.dispatch("GET", "/api/press/reconciliation")
        self.assertEqual(code, 200)
        self.assertEqual(recon["adopted_batch_keys"], ["http-slice"])

        code, ev = self.app.dispatch("GET", "/api/press/eccentric-loads?adopted=1&anvil_axis=Z-")
        self.assertEqual(code, 200)
        self.assertTrue(ev["records"])
        self.assertTrue(all(r["anvil_axis"] == "Z-" and r["adopted"] for r in ev["records"]))

        code, rb = self.app.dispatch("POST", "/api/press/rollback", {"batch_key": "http-slice"})
        self.assertEqual(code, 200)
        self.assertEqual(rb["eccentric_reconciliation"]["adopted_count"], 0)

        code, recon2 = self.app.dispatch("GET", "/api/press/eccentric-loads?adopted_only=true")
        self.assertEqual(code, 200)
        self.assertEqual(recon2["count"], 0)

    def test_missing_axis_http_returns_409_with_coverage_reason(self) -> None:
        rows = [r.to_dict() for r in chamber_readings(drop_axes=("Y+", "Y-"))]
        code, body = self.app.dispatch(
            "POST", "/api/press/cycles", {"batch_key": "http-missing", "readings": rows}
        )
        self.assertEqual(code, 409)
        self.assertEqual(body["status"], "HELD")
        self.assertIn("missing_anvil_axes", body["parity"]["hold_reason"])


class TestLegacySchemaMigration(unittest.TestCase):
    """An old shielded_anvils table without evidence columns must migrate and accept records."""

    def test_opening_legacy_db_migrates_shield_table(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_file = Path(tmp) / "legacy.db"
            conn = sqlite3.connect(db_file)
            conn.execute(
                "CREATE TABLE shielded_anvils ("
                "shield_id INTEGER PRIMARY KEY AUTOINCREMENT, batch_key TEXT NOT NULL, "
                "press_id TEXT NOT NULL, anvil_axis TEXT NOT NULL, oil_pressure_mpa REAL NOT NULL, "
                "delta_from_median_mpa REAL NOT NULL, action TEXT NOT NULL, scale_factor REAL NOT NULL, "
                "reason TEXT NOT NULL, created_at TEXT NOT NULL)"
            )
            conn.commit()
            conn.close()

            ledger = CycleLedgerService(db_file)
            try:
                verify = PressVerifyService(ledger=ledger)
                result = verify.run_synthesis_batch(chamber_readings(), batch_key="legacy-migrate")
                self.assertEqual(result.status, "COMMITTED")
                recon = ledger.reconcile_eccentric_loads()
                self.assertEqual(recon.adopted_count, result.eccentric_record_count)
                row = recon.adopted_records[0]
                self.assertEqual(row.cycle_ts, BASE_TS)
                self.assertEqual(row.active_axes, 6)
            finally:
                ledger.close()


if __name__ == "__main__":
    unittest.main()
