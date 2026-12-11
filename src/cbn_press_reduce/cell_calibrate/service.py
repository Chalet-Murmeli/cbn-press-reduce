"""Shift-invariant calibration, thermocouple sentinel isolation, and zero-variance guard."""

from __future__ import annotations

import math
from decimal import Decimal, localcontext
from typing import Sequence

from cbn_press_reduce.anvil_ingest.contracts import FEATURE_NAMES, AnvilReading
from cbn_press_reduce.cell_calibrate.contracts import (
    CalibratedSample,
    CalibrationBatchResult,
    ChannelStats,
    ThermocoupleFault,
)
from cbn_press_reduce.cycle_ledger.contracts import SynthesisRecipe
from cbn_press_reduce.cycle_ledger.service import CycleLedgerService

SENTINEL_CODES: frozenset[float] = frozenset({-999.0, -9999.0, 99999.0, 999999.0})
ZERO_VARIANCE_EPS: float = 1e-12
DECIMAL_PREC: int = 40


class CellCalibrateService:
    """Calibrates six-anvil synthesis chamber signals using active recipe baselines."""

    def __init__(self, ledger: CycleLedgerService | None = None) -> None:
        self._ledger = ledger

    def resolve_recipe(self, recipe: SynthesisRecipe | None = None) -> SynthesisRecipe:
        """Return explicit pinned recipe or fetch active version from cycle_ledger."""
        if recipe is not None:
            return recipe
        if self._ledger is None:
            raise ValueError("Either an explicit SynthesisRecipe or CycleLedgerService is required")
        return self._ledger.get_active_recipe()

    @staticmethod
    def _fault(reading: AnvilReading, channel: str, value: str, reason: str) -> ThermocoupleFault:
        return ThermocoupleFault(
            sample_key=reading.sample_key,
            press_id=reading.press_id,
            anvil_axis=reading.anvil_axis,
            fault_channel=channel,
            observed_value=value,
            reason=reason,
        )

    def detect_sensor_fault(self, reading: AnvilReading) -> ThermocoupleFault | None:
        """Identify broken thermocouples, non-finite values, or sentinel error codes."""
        if reading.is_blank_slot:
            return None
        for channel, val in zip(FEATURE_NAMES, reading.raw_feature_tuple()):
            if not math.isfinite(val):
                return self._fault(reading, channel, str(val), "non_finite_sensor_reading")
            if val in SENTINEL_CODES:
                return self._fault(reading, channel, f"{val:.6g}", "broken_thermocouple_sentinel")
        if reading.cavity_temp_k <= 0.0:
            return self._fault(
                reading, "cavity_temp_k", f"{reading.cavity_temp_k:.6g}", "non_positive_kelvin_temperature"
            )
        if reading.oil_pressure_mpa < 0.0:
            return self._fault(
                reading, "oil_pressure_mpa", f"{reading.oil_pressure_mpa:.6g}", "negative_hydraulic_pressure"
            )
        if not math.isfinite(reading.target_cell_gpa) or reading.target_cell_gpa <= 0.0:
            return self._fault(
                reading, "target_cell_gpa", str(reading.target_cell_gpa), "invalid_target_cell_pressure"
            )
        return None

    def compute_shift_invariant_stats(self, readings: Sequence[AnvilReading]) -> tuple[ChannelStats, ...]:
        """Compute exact anchor-shifted mean and variance immune to large-offset cancellation."""
        valid = sorted(
            (r for r in readings if not r.is_blank_slot and self.detect_sensor_fault(r) is None),
            key=lambda r: r.sample_key,
        )
        count = len(valid)
        stats: list[ChannelStats] = []
        with localcontext() as ctx:
            ctx.prec = DECIMAL_PREC
            for idx, name in enumerate(FEATURE_NAMES):
                if count == 0:
                    stats.append(ChannelStats(name, 0, 0.0, 0.0, 0.0, 0.0, True))
                    continue
                values = [Decimal(str(r.raw_feature_tuple()[idx])) for r in valid]
                anchor_dec = values[0]
                deltas = [v - anchor_dec for v in values]
                delta_mean = sum(deltas, Decimal(0)) / Decimal(count)
                mean_dec = anchor_dec + delta_mean
                var_f = float(sum(((d - delta_mean) ** 2 for d in deltas), Decimal(0)) / Decimal(count))
                zero_var = var_f < ZERO_VARIANCE_EPS
                stats.append(
                    ChannelStats(
                        channel_name=name,
                        active_count=count,
                        anchor=float(anchor_dec),
                        mean=float(mean_dec),
                        variance=0.0 if zero_var else var_f,
                        std_dev=0.0 if zero_var else math.sqrt(var_f),
                        zero_variance=zero_var,
                    )
                )
        return tuple(stats)

    def normalize_dynamic_zscores(
        self, readings: Sequence[AnvilReading]
    ) -> tuple[dict[str, tuple[float, ...]], tuple[ChannelStats, ...]]:
        """Normalize active readings via anchor-shifted z-scores with zero-variance guard."""
        stats = self.compute_shift_invariant_stats(readings)
        z_map: dict[str, tuple[float, ...]] = {}
        with localcontext() as ctx:
            ctx.prec = DECIMAL_PREC
            for reading in readings:
                if reading.is_blank_slot:
                    z_map[reading.sample_key] = (0.0, 0.0, 0.0, 0.0, 0.0)
                    continue
                if self.detect_sensor_fault(reading) is not None:
                    continue
                raw = reading.raw_feature_tuple()
                row_z = [
                    0.0
                    if (st.zero_variance or st.std_dev < ZERO_VARIANCE_EPS)
                    else float((Decimal(str(raw[i])) - Decimal(str(st.mean))) / Decimal(str(st.std_dev)))
                    for i, st in enumerate(stats)
                ]
                z_map[reading.sample_key] = tuple(row_z)
        return z_map, stats

    def calibrate_batch(
        self,
        readings: Sequence[AnvilReading],
        recipe: SynthesisRecipe | None = None,
    ) -> CalibrationBatchResult:
        """Calibrate a batch against a pinned recipe with exact shift-invariant scaling."""
        active_recipe = self.resolve_recipe(recipe)
        baselines = active_recipe.baselines_tuple()
        scales = active_recipe.scales_tuple()
        stats = self.compute_shift_invariant_stats(readings)
        calibrated: list[CalibratedSample] = []
        faults: list[ThermocoupleFault] = []
        active_count = 0
        blank_count = 0

        with localcontext() as ctx:
            ctx.prec = DECIMAL_PREC
            base_decs = [Decimal(str(b)) for b in baselines]
            scale_decs = [Decimal(str(s)) for s in scales]
            for reading in readings:
                if reading.is_blank_slot:
                    blank_count += 1
                    calibrated.append(
                        CalibratedSample(
                            reading.sample_key, reading.press_id, reading.anvil_axis, reading.cycle_ts,
                            0.0, (0.0, 0.0, 0.0, 0.0, 0.0), 0.0, 0.0, True,
                            active_recipe.recipe_id, active_recipe.version,
                        )
                    )
                    continue
                fault = self.detect_sensor_fault(reading)
                if fault is not None:
                    faults.append(fault)
                    continue
                raw = reading.raw_feature_tuple()
                vals = [
                    0.0
                    if abs(scales[i]) < ZERO_VARIANCE_EPS
                    else float((Decimal(str(raw[i])) - base_decs[i]) / scale_decs[i])
                    for i in range(5)
                ]
                active_count += 1
                calibrated.append(
                    CalibratedSample(
                        reading.sample_key, reading.press_id, reading.anvil_axis, reading.cycle_ts,
                        reading.oil_pressure_mpa, (vals[0], vals[1], vals[2], vals[3], vals[4]),
                        reading.target_cell_gpa, float(reading.sample_conf), False,
                        active_recipe.recipe_id, active_recipe.version,
                    )
                )

        zero_vars = tuple(
            st.channel_name
            for idx, st in enumerate(stats)
            if st.zero_variance or abs(scales[idx]) < ZERO_VARIANCE_EPS
        )
        return CalibrationBatchResult(
            recipe_id=active_recipe.recipe_id,
            recipe_version=active_recipe.version,
            samples=tuple(calibrated),
            faults=tuple(faults),
            channel_stats=stats,
            active_count=active_count,
            blank_count=blank_count,
            zero_variance_channels=zero_vars,
        )
