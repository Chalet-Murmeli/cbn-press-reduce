"""Exact fixed-point integer reduction service for six-anvil cubic press shards."""

from __future__ import annotations

from collections import defaultdict
from decimal import ROUND_HALF_EVEN, Decimal, localcontext
from typing import Iterable, Sequence

from cbn_press_reduce.anvil_ingest.contracts import ANVIL_AXES
from cbn_press_reduce.cell_calibrate.contracts import CalibratedSample
from cbn_press_reduce.hex_merge.contracts import (
    FEATURE_DIM,
    TICK_SCALE,
    AxisReductionSummary,
    GradientShard,
    MergedGradientResult,
)

_DEC_SCALE = Decimal(TICK_SCALE)
_DEC_HALF = Decimal("0.5")
_DECIMAL_PREC = 44


class HexMergeService:
    """Computes and merges six-anvil calibration gradients via exact fixed-point sums."""

    @staticmethod
    def _to_tick(value: Decimal) -> int:
        return int((value * _DEC_SCALE).quantize(Decimal("1"), rounding=ROUND_HALF_EVEN))

    @staticmethod
    def _validate_weights(weights: Sequence[float]) -> tuple[Decimal, ...]:
        if len(weights) != FEATURE_DIM:
            raise ValueError(f"Expected {FEATURE_DIM} weights, received {len(weights)}")
        return tuple(Decimal(str(w)) for w in weights)

    def compute_sample_shard(
        self,
        sample: CalibratedSample,
        weights: Sequence[float],
        bias: float,
    ) -> GradientShard:
        """Compute exact integer-tick gradient contribution for one calibrated sample."""
        if sample.is_blank_slot or sample.effective_weight <= 0.0:
            return GradientShard(sample.sample_key, (0, 0, 0, 0, 0), 0, 0, 0, 0, 1, ())

        with localcontext() as ctx:
            ctx.prec = _DECIMAL_PREC
            w_decs = self._validate_weights(weights)
            b_dec = Decimal(str(bias))
            x_decs = tuple(Decimal(str(x)) for x in sample.features)
            eff_w = Decimal(str(sample.effective_weight))
            pred = b_dec + sum((w * x for w, x in zip(w_decs, x_decs)), Decimal(0))
            residual = pred - Decimal(str(sample.target_cell_gpa))
            w_res = eff_w * residual
            g_ticks = tuple(self._to_tick(w_res * x) for x in x_decs)
            b_tick = self._to_tick(w_res)
            l_tick = self._to_tick(_DEC_HALF * eff_w * residual * residual)
            w_tick = self._to_tick(eff_w)

        return GradientShard(
            shard_id=sample.sample_key,
            grad_ticks=(g_ticks[0], g_ticks[1], g_ticks[2], g_ticks[3], g_ticks[4]),
            bias_tick=b_tick,
            loss_tick=l_tick,
            weight_tick=w_tick,
            active_count=1,
            masked_count=0,
            axis_counts=((sample.anvil_axis, 1),),
        )

    def merge_shards(self, shards: Iterable[GradientShard], merged_id: str = "merged") -> GradientShard:
        """Combine arbitrarily ordered shards via exact associative integer addition."""
        gt = [0, 0, 0, 0, 0]
        b_sum = l_sum = w_sum = active_cnt = masked_cnt = 0
        axis_map: dict[str, int] = defaultdict(int)
        for shard in shards:
            for i in range(FEATURE_DIM):
                gt[i] += shard.grad_ticks[i]
            b_sum += shard.bias_tick
            l_sum += shard.loss_tick
            w_sum += shard.weight_tick
            active_cnt += shard.active_count
            masked_cnt += shard.masked_count
            for axis_name, cnt in shard.axis_counts:
                axis_map[axis_name] += cnt
        return GradientShard(
            shard_id=merged_id,
            grad_ticks=(gt[0], gt[1], gt[2], gt[3], gt[4]),
            bias_tick=b_sum,
            loss_tick=l_sum,
            weight_tick=w_sum,
            active_count=active_cnt,
            masked_count=masked_cnt,
            axis_counts=tuple(sorted(axis_map.items())),
        )

    def compute_batch_shard(
        self,
        samples: Sequence[CalibratedSample],
        weights: Sequence[float],
        bias: float,
        shard_id: str = "batch",
    ) -> GradientShard:
        """Accumulate a micro-batch into an order-invariant integer-tick GradientShard."""
        self._validate_weights(weights)
        pieces = (self.compute_sample_shard(s, weights, bias) for s in samples)
        return self.merge_shards(pieces, merged_id=shard_id)

    def finalize_shard(self, shard: GradientShard) -> MergedGradientResult:
        """Convert integer-tick sums into normalized mean gradient and weighted loss."""
        if shard.weight_tick <= 0 or shard.active_count == 0:
            return MergedGradientResult(
                (0.0, 0.0, 0.0, 0.0, 0.0), 0.0, 0.0, 0.0, 0, shard.masked_count, shard
            )
        with localcontext() as ctx:
            ctx.prec = _DECIMAL_PREC
            w_dec = Decimal(shard.weight_tick)
            mg = tuple(float(Decimal(t) / w_dec) for t in shard.grad_ticks)
            mean_b = float(Decimal(shard.bias_tick) / w_dec)
            mean_l = float(Decimal(shard.loss_tick) / w_dec)
            total_w = float(w_dec / _DEC_SCALE)
        return MergedGradientResult(
            mean_grad=(mg[0], mg[1], mg[2], mg[3], mg[4]),
            mean_bias_grad=mean_b,
            mean_loss=mean_l,
            total_weight=total_w,
            active_count=shard.active_count,
            masked_count=shard.masked_count,
            combined_shard=shard,
        )

    def reduce_samples(
        self,
        samples: Sequence[CalibratedSample],
        weights: Sequence[float],
        bias: float,
        micro_batch_size: int | None = None,
    ) -> MergedGradientResult:
        """Reduce samples either in one pass or across micro-batch shards equivalently."""
        if micro_batch_size is None or micro_batch_size <= 0 or micro_batch_size >= len(samples):
            return self.finalize_shard(self.compute_batch_shard(samples, weights, bias, "full"))
        shards = [
            self.compute_batch_shard(samples[start : start + micro_batch_size], weights, bias, f"mb-{idx}")
            for idx, start in enumerate(range(0, len(samples), micro_batch_size))
        ]
        return self.finalize_shard(self.merge_shards(shards, merged_id="micro_merged"))

    def summarize_by_axis(
        self,
        samples: Sequence[CalibratedSample],
        weights: Sequence[float],
        bias: float,
    ) -> tuple[AxisReductionSummary, ...]:
        """Compute deterministic residual and loss breakdowns for each anvil axis."""
        grouped: dict[str, list[CalibratedSample]] = {axis: [] for axis in ANVIL_AXES}
        for sample in samples:
            if not sample.is_blank_slot and sample.effective_weight > 0.0 and sample.anvil_axis in grouped:
                grouped[sample.anvil_axis].append(sample)
        summaries: list[AxisReductionSummary] = []
        for axis in ANVIL_AXES:
            rows = sorted(grouped[axis], key=lambda s: s.sample_key)
            if not rows:
                summaries.append(AxisReductionSummary(axis, 0, 0.0, 0.0, 0.0))
                continue
            merged = self.finalize_shard(self.compute_batch_shard(rows, weights, bias, f"axis-{axis}"))
            summaries.append(
                AxisReductionSummary(
                    anvil_axis=axis,
                    active_count=merged.active_count,
                    effective_weight_sum=merged.total_weight,
                    mean_loss=merged.mean_loss,
                    mean_residual_gpa=merged.mean_bias_grad,
                )
            )
        return tuple(summaries)
