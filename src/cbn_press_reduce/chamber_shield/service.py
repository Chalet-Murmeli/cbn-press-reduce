"""Deterministic six-anvil overpressure arbitration and cross-axis imbalance detection."""

from __future__ import annotations

import math
from collections import defaultdict
from decimal import Decimal, localcontext
from typing import Sequence

from cbn_press_reduce.anvil_ingest.contracts import ANVIL_AXES, AnvilReading
from cbn_press_reduce.cell_calibrate.contracts import CalibratedSample
from cbn_press_reduce.chamber_shield.contracts import (
    AnvilShieldDecision,
    AxisPressureProfile,
    ChamberShieldReport,
    EccentricLoadEvidence,
    EccentricLoadReport,
    ShieldPolicy,
)
from cbn_press_reduce.cycle_ledger.contracts import ShieldedAnvilRecord, SynthesisRecipe


class ChamberShieldService:
    """Protects calibration gradients against overpressure spikes and anvil load asymmetry."""

    def __init__(self, policy: ShieldPolicy | None = None) -> None:
        self._policy = policy or ShieldPolicy()

    def arbitrate_sample(
        self,
        sample: CalibratedSample,
        recipe: SynthesisRecipe,
    ) -> tuple[CalibratedSample, AnvilShieldDecision]:
        """Evaluate one sample against recipe hydraulic limits without batch-size dependence."""
        if sample.is_blank_slot:
            decision = AnvilShieldDecision(
                sample.sample_key, sample.press_id, sample.anvil_axis,
                0.0, recipe.baseline_oil_mpa, 0.0, "BLANK_MASKED", 0.0, "blank_slot_zero_weight",
            )
            return sample, decision

        ref_mpa = recipe.baseline_oil_mpa
        limit_delta = max(recipe.overpressure_delta_mpa, 1e-6)
        max_safe = recipe.max_safe_oil_mpa
        oil = sample.oil_pressure_mpa
        delta = abs(oil - ref_mpa)
        quarantine_delta = limit_delta * self._policy.quarantine_multiplier

        if oil > max_safe:
            action, scale, reason = "QUARANTINE", 0.0, f"exceeds_max_safe_oil_mpa({oil:.2f}>{max_safe:.2f})"
        elif delta > quarantine_delta:
            action, scale, reason = "QUARANTINE", 0.0, f"severe_pressure_deviation({delta:.2f}>{quarantine_delta:.2f})"
        elif delta > limit_delta:
            with localcontext() as ctx:
                ctx.prec = 28
                raw_scale = float(Decimal(str(limit_delta)) / Decimal(str(delta)))
            action = "DOWNWEIGHT"
            scale = max(raw_scale, self._policy.min_downweight_scale)
            reason = f"moderate_overpressure_delta({delta:.2f}>{limit_delta:.2f})"
        else:
            action, scale, reason = "ACCEPT", 1.0, "within_nominal_envelope"

        new_weight = 0.0 if action == "QUARANTINE" else float(
            Decimal(str(sample.effective_weight)) * Decimal(str(scale))
        )
        adjusted = CalibratedSample(
            sample.sample_key, sample.press_id, sample.anvil_axis, sample.cycle_ts,
            sample.oil_pressure_mpa, sample.features, sample.target_cell_gpa,
            new_weight, False, sample.recipe_id, sample.recipe_version,
        )
        decision = AnvilShieldDecision(
            sample.sample_key, sample.press_id, sample.anvil_axis,
            oil, ref_mpa, delta, action, scale, reason,
        )
        return adjusted, decision

    def evaluate_batch(
        self,
        samples: Sequence[CalibratedSample],
        recipe: SynthesisRecipe,
        batch_key: str = "",
    ) -> ChamberShieldReport:
        """Apply recipe-anchored safety arbitration across a calibrated sample batch."""
        shielded: list[CalibratedSample] = []
        decisions: list[AnvilShieldDecision] = []
        ledger_records: list[ShieldedAnvilRecord] = []
        accepted = downweighted = quarantined = blank_masked = 0

        for sample in samples:
            adj, dec = self.arbitrate_sample(sample, recipe)
            shielded.append(adj)
            decisions.append(dec)
            if dec.action == "BLANK_MASKED":
                blank_masked += 1
            elif dec.action == "ACCEPT":
                accepted += 1
            else:
                if dec.action == "DOWNWEIGHT":
                    downweighted += 1
                else:
                    quarantined += 1
                ledger_records.append(
                    ShieldedAnvilRecord(
                        batch_key=batch_key,
                        press_id=dec.press_id,
                        anvil_axis=dec.anvil_axis,
                        oil_pressure_mpa=dec.oil_pressure_mpa,
                        delta_from_median_mpa=dec.delta_mpa,
                        action=dec.action,
                        scale_factor=dec.scale_factor,
                        reason=dec.reason,
                    )
                )

        ledger_records.sort(key=lambda r: (r.press_id, r.anvil_axis, r.oil_pressure_mpa, r.action))
        return ChamberShieldReport(
            shielded_samples=tuple(shielded),
            decisions=tuple(decisions),
            ledger_records=tuple(ledger_records),
            accepted_count=accepted,
            downweighted_count=downweighted,
            quarantined_count=quarantined,
            blank_masked_count=blank_masked,
        )

    def measure_eccentric_loads(
        self,
        readings: Sequence[AnvilReading],
        recipe: SynthesisRecipe,
        batch_key: str = "",
        *,
        min_axes: int | None = None,
    ) -> EccentricLoadReport:
        """Compute true cross-axis eccentric load from *measured* oil pressures.

        Unlike :meth:`arbitrate_sample`, whose ``delta`` is anchored to the recipe baseline,
        this groups raw sensor readings by ``(press_id, cycle_ts)``, takes the exact median of
        the observed axis oil pressures and reports ``|oil - median|`` as the eccentric-load
        value. Rows whose thermocouple is broken still contribute hydraulic measurements, so
        maintenance can inspect measured-supported imbalance even when temperature channels
        are isolated or several axes are missing.

        The result is independent of input ordering and of how the batch was sliced: feeding
        the union of out-of-order slices yields the same evidence as the whole batch.
        """
        section_min_axes = int(self._policy.eccentric_min_axes if min_axes is None else min_axes)
        threshold = max(recipe.overpressure_delta_mpa, 1e-6)
        quarantine_delta = threshold * self._policy.quarantine_multiplier
        max_safe = recipe.max_safe_oil_mpa

        measured_rows = [
            item
            for item in readings
            if not item.is_blank_slot
            and isinstance(item.oil_pressure_mpa, (int, float))
            and math.isfinite(float(item.oil_pressure_mpa))
            and float(item.oil_pressure_mpa) > 0.0
        ]
        grouped: dict[tuple[str, int], list[AnvilReading]] = defaultdict(list)
        for item in measured_rows:
            grouped[(item.press_id.strip(), int(item.cycle_ts))].append(item)

        evidences: list[EccentricLoadEvidence] = []
        profiles: list[AxisPressureProfile] = []
        ledger_records: list[ShieldedAnvilRecord] = []
        full_sections = partial_sections = 0
        eccentric_count = downweighted_count = quarantined_count = 0
        max_delta = 0.0

        for press_id, cycle_ts in sorted(grouped):
            rows = sorted(grouped[(press_id, cycle_ts)], key=lambda r: (r.anvil_axis, r.sample_key))
            axis_set = sorted({r.anvil_axis for r in rows if r.anvil_axis in ANVIL_AXES})
            active_axes = len(axis_set)
            if active_axes < section_min_axes:
                continue

            median_mpa = self._exact_median([r.oil_pressure_mpa for r in rows])
            missing_axes = tuple(axis for axis in ANVIL_AXES if axis not in axis_set)
            if not missing_axes:
                full_sections += 1
                status = "FULL_SIX_AXIS"
            else:
                partial_sections += 1
                status = "PARTIAL_AXIS_SUPPORT"

            asymmetric_axes: list[str] = []
            section_max_delta = 0.0
            for row in rows:
                oil = float(row.oil_pressure_mpa)
                delta = abs(oil - median_mpa)
                section_max_delta = max(section_max_delta, delta)
                max_delta = max(max_delta, delta)
                if delta > threshold and row.anvil_axis not in asymmetric_axes:
                    asymmetric_axes.append(row.anvil_axis)

                if oil > max_safe or delta > quarantine_delta:
                    action, scale, reason = (
                        "QUARANTINE",
                        0.0,
                        f"cross_axis_severe_eccentric({delta:.2f}>{quarantine_delta:.2f},"
                        f"median={median_mpa:.2f})",
                    )
                elif delta > threshold:
                    with localcontext() as ctx:
                        ctx.prec = 28
                        raw_scale = float(Decimal(str(threshold)) / Decimal(str(delta)))
                    action = "DOWNWEIGHT"
                    scale = max(raw_scale, self._policy.min_downweight_scale)
                    reason = (
                        f"cross_axis_eccentric_load(delta_from_median={delta:.2f}>"
                        f"{threshold:.2f},median={median_mpa:.2f})"
                    )
                else:
                    action, scale, reason = (
                        "ACCEPT",
                        1.0,
                        f"cross_axis_balanced(delta_from_median={delta:.2f})",
                    )

                eccentric = action in {"DOWNWEIGHT", "QUARANTINE"}
                if eccentric:
                    eccentric_count += 1
                    if action == "DOWNWEIGHT":
                        downweighted_count += 1
                    else:
                        quarantined_count += 1

                evidences.append(
                    EccentricLoadEvidence(
                        batch_key=batch_key,
                        press_id=press_id,
                        cycle_ts=cycle_ts,
                        anvil_axis=row.anvil_axis,
                        sample_key=row.sample_key,
                        oil_pressure_mpa=oil,
                        median_oil_mpa=median_mpa,
                        delta_from_median_mpa=delta,
                        active_axes=active_axes,
                        expected_axes=len(ANVIL_AXES),
                        missing_axes=missing_axes,
                        measured_support=True,
                        eccentric=eccentric,
                        action=action,
                        scale_factor=scale,
                        reason=reason,
                        evidence_status=status,
                    )
                )
                if eccentric:
                    ledger_records.append(
                        ShieldedAnvilRecord(
                            batch_key=batch_key,
                            press_id=press_id,
                            anvil_axis=row.anvil_axis,
                            oil_pressure_mpa=oil,
                            delta_from_median_mpa=delta,
                            action=action,
                            scale_factor=scale,
                            reason=reason,
                            cycle_ts=cycle_ts,
                            median_oil_mpa=median_mpa,
                            active_axes=active_axes,
                            missing_axes=missing_axes,
                            measured_support=True,
                        )
                    )

            profiles.append(
                AxisPressureProfile(
                    press_id=press_id,
                    cycle_ts=cycle_ts,
                    active_axes=active_axes,
                    median_oil_mpa=median_mpa,
                    max_delta_mpa=section_max_delta,
                    asymmetric_axes=tuple(sorted(asymmetric_axes)),
                )
            )

        evidences = tuple(
            sorted(
                evidences,
                key=lambda e: (e.press_id, e.cycle_ts, e.anvil_axis, e.sample_key),
            )
        )
        ledger_records.sort(
            key=lambda r: (
                r.press_id,
                r.cycle_ts if r.cycle_ts is not None else -1,
                r.anvil_axis,
                r.oil_pressure_mpa,
                r.action,
            )
        )
        return EccentricLoadReport(
            batch_key=batch_key,
            evidences=evidences,
            profiles=tuple(profiles),
            ledger_records=tuple(ledger_records),
            cross_section_count=full_sections + partial_sections,
            full_section_count=full_sections,
            partial_section_count=partial_sections,
            supported_evidence_count=len(evidences),
            eccentric_axis_count=eccentric_count,
            downweighted_count=downweighted_count,
            quarantined_count=quarantined_count,
            max_delta_mpa=max_delta,
        )

    # Descriptive aliases for the same measured-eccentricity analysis entry point.
    compute_eccentric_loads = measure_eccentric_loads
    analyze_eccentric_loads = measure_eccentric_loads
    audit_eccentric_loads = measure_eccentric_loads
    evaluate_eccentric_loads = measure_eccentric_loads
    extract_eccentric_loads = measure_eccentric_loads
    compute_eccentric = measure_eccentric_loads
    analyze_eccentric = measure_eccentric_loads

    @staticmethod
    def _exact_median(values: Sequence[float]) -> float:
        ordered = sorted(Decimal(str(v)) for v in values)
        n = len(ordered)
        if n == 0:
            return 0.0
        mid = n // 2
        if n % 2 == 1:
            return float(ordered[mid])
        return float((ordered[mid - 1] + ordered[mid]) / Decimal(2))

    def audit_six_anvil_asymmetry(
        self,
        samples: Sequence[CalibratedSample],
        recipe: SynthesisRecipe,
    ) -> tuple[AxisPressureProfile, ...]:
        """Measure cross-axis hydraulic imbalance per (press_id, cycle_ts) ignoring blanks."""
        grouped: dict[tuple[str, int], list[CalibratedSample]] = defaultdict(list)
        for item in samples:
            if not item.is_blank_slot:
                grouped[(item.press_id, item.cycle_ts)].append(item)

        profiles: list[AxisPressureProfile] = []
        threshold = max(recipe.overpressure_delta_mpa, 1e-6)
        for press_id, cycle_ts in sorted(grouped):
            rows = sorted(grouped[(press_id, cycle_ts)], key=lambda s: s.anvil_axis)
            if len(rows) < self._policy.min_axes_for_asymmetry:
                continue
            median_mpa = self._exact_median([r.oil_pressure_mpa for r in rows])
            max_delta = 0.0
            asymmetric: list[str] = []
            for row in rows:
                diff = abs(row.oil_pressure_mpa - median_mpa)
                max_delta = max(max_delta, diff)
                if diff > threshold:
                    asymmetric.append(row.anvil_axis)
            profiles.append(
                AxisPressureProfile(
                    press_id=press_id,
                    cycle_ts=cycle_ts,
                    active_axes=len(rows),
                    median_oil_mpa=median_mpa,
                    max_delta_mpa=max_delta,
                    asymmetric_axes=tuple(asymmetric),
                )
            )
        return tuple(profiles)


# Compatibility facade: the measured eccentric-load analyzer lives on the shield service,
# but callers may address it under the dedicated evidence-service name.
EccentricLoadService = ChamberShieldService
